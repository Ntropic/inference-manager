# vLLM upstream tracker

This tracker records backend options and patches required by upstream bugs or
missing features. It lives beside the active vLLM plugin's code and catalogs in
`~/.inference-manager/backends/vllm/`; the repository provides the same layout under
`.inference-manager/backends/vllm/`. Installation offers bundled updates before
backend installation choices. Selected updates replace shipped files/declarations
while preserving custom additions (backups are opt-in); uncheck a component to keep its
local edits. Root settings, `.env` and existing runtimes remain unchanged.

Ask: `Check this file against current upstream and update Last check.`

For every new monkeypatch, record where the idea/code came from in its header,
this tracker, and the relevant `../../models/vllm/*.yaml` comments. Keep the repository
template and active configuration consistent when publishing a change. Use `(vLLM)`, `(FlashInfer)`, or `(NVFP4-vLLM)` with the
source PR/commit link for others' work. Use `(local)` / `ours` only for substantive
fixes beyond existing upstream work, and describe the exact additional behavior.
Rediscovering the same fix, converting it to a monkeypatch, selecting a subset,
or adding tests/benchmarks does not earn local attribution. Credit an equivalent
upstream fix even if it was found after implementation. Record validation
separately from attribution. For mixed work, distinguish the upstream fix from
the additional local behavior. A related issue/PR is context, not automatically
the source of our patch. Keep optional patches commented out unless enabled explicitly.

## Last check

### 2026-11-24: Inkling Mini KV-cache options

The installed Inkling2 DSpark SM12x implementation forces its draft KV cache
to BF16 because target FP8's unit scale is unsuitable for unnormalized draft
values. The SM12x attention reader assumes unit-scale E4M3; removing the guard
does not provide the scale-aware read, write, and calibration needed for an
FP8 draft cache. No tested upstream Inkling2 SM12x FP8 draft-KV implementation
was found. [vLLM #69096](https://github.com/vllm-project/vllm/pull/69096)
changes the draft cache writer, but its FP8 draft branch was not tested on
SM12x and the BF16 restriction remains.

No verified NVFP4 KV implementation for Inkling2 or its DSpark draft was found.
[vllm-quantpack](https://github.com/jramirez-uab/vllm-quantpack) reports
Inkling2 DSpark support with alternative int4 and mixed int8/int4 target KV;
these are not NVFP4 and were reported with EXL3 weights and a different nightly.
They have not been validated with this checkpoint or runtime.

[vLLM #69181](https://github.com/vllm-project/vllm/pull/69181) is a draft
SM12x short-convolution cache optimization addressing the large reservation
described in [#54703](https://github.com/vllm-project/vllm/issues/54703).
The author reports RTX 5090 output equivalence and a larger context. The local
backport passes the upstream allocation checks and an isolated RTX 5090 kernel
comparison. The pruned model has also run with DSpark, CPU KV offload and CPU
vision; measured GPU KV capacity was 457,889 tokens. CPU KV retrieval and
long-context prefix-cache equivalence remain unverified.

### 2026-11-23: Inkling Mini nightly migration

The shared CUDA recipes now pin the official November 23 wheel at
`8d5e012ab97fb267da35b23941538f8a523b7fc2`, version
`0.34.0rc1.dev1205+g8d5e012ab`, with FlashInfer 0.7.4. The published Inkling
recipe calls this the nightly pending 0.35; the wheel still carries a 0.34
prerelease label. Inkling uses the same managed runtime as Qwen.

All maintained 0.34 patch declarations now target this exact nightly. The
shared-MTP-weight patch imports `PPMissingLayer` and `get_pp_group` from their
owners because upstream Qwen MTP no longer re-exports them. The remaining
maintained transforms still match the new sources, including the eight
accepted-token bounds rewrites, DFlash, and the FlashInfer split-KV override.
Historical opt-in 0.32 diagnostics remain pinned to their original stack.

Validation covers patch application on the real wheel without CUDA initialization,
CPU regression checks, dependency compatibility, and the installer's CUDA
compiler/header/link check. No model inference or long GPU stability replay
was performed for this migration.

### 2026-11-18: async prefill planner trial

The QUASAR pruned MTP3 variant selects a FlashInfer 0.7.3 adaptation of
[FlashInfer #7157](https://github.com/flashinfer-ai/flashinfer/pull/7157).
It alternates two pinned host buffers for native paged and ragged prefill
planning and waits before reusing a slot whose copy is still in flight.
Keep the existing outer fence for this trial. Draft
[#9242](https://github.com/flashinfer-ai/flashinfer/pull/9242) covers native
decode planners, so it is outside this XQA decode trial.
Source composition and buffer reuse passed CPU checks. GPU behavior remains
unverified until the patched replay completes.

### 2026-11-18: vLLM 0.34 migration

Both CUDA recipes target vLLM 0.34.0, FlashInfer 0.7.3, and CuTe DSL 4.8.0.
FlashInfer 0.7.3 includes #5176 in the scheduler and the four graph-mask
consumers, so the old backport stays available for 0.32 and is no longer
selected. The DFlash2 backport clamps selector IDs before the new scorer
dispatch and uses the renamed FA2 NVFP4 flag. The Triton bit-85 patch applies
its existing descriptor transform through Triton 3.8's file-based compiler
hook. Stale offload cleanup recognizes numbered shared-memory segments.

The default CUDA recipe was installed through Inference Manager; the
previous runtime and bundled configuration backup were preserved. The
selected patches were checked together on the installed wheel with CUDA
hidden. The six opt-in diagnostic and experimental patches still pin 0.32.
No service restart, model launch, or GPU crash replay was performed.

### 2026-10-18: vLLM 0.32 migration

Installed through `inference-manager install vllm --version 0.32.0 --yes`.
CUDA recipes and both patch/config trees now target 0.32.0, FlashInfer
0.7.0.post1 and CuTe DSL 4.8.0 (Quack 0.6.5). The SM120 PR59791 bundle
is retired in favor of upstream #46963/#60452; the upstream slot-mapping
writer is not the same implementation as the removed native writer.
Qwen accepted-token bounds now preserve 0.32's pure-speculative fast path.
Other retained patch source transformations apply successfully to this wheel.
Validation: 39 focused tests passed, 15 optional/legacy tests skipped;
CuTe ABI/JIT checks and a separate five-shape B12x GPU numerical test passed.
No long request-pair replay or model restart was performed. Runtime features
remain unchanged (default isolation variant: FP8 KV, MTP3, eager, PDL off,
async/prefix caching/offloading off). These checks do not establish stability.

### 2026-10-07: patch-free FP8 comparison staged

The FP8 isolation run also lost the GPU at 21:07:21. At the user's request,
the default variant now sets `monkey_patches: []`, disabling all inherited and
variant patches. Repository and home registry resolution both confirm an empty
list. FP8 KV, NVFP4 weights, the B12x backend and reduced settings are unchanged;
B12x will now use its upstream implementation rather than our cp.async override.
Patch files are retained for other models and optional compatibility tests.
GPU access is still lost; this configuration has not been launched or tested
on GPU yet and requires recovery/reboot first.

### 2026-10-07: FP8 KV comparison

The default isolation variant now overrides `kv-cache-dtype: fp8` in both
catalogs. Runtime confirms FP8 E4M3, with 412,378 KV tokens and the unchanged
262,144 context limit. NVFP4 weights, B12x, patch selections and reduced-speed
settings remain unchanged. The same reconstructed continuation completed with
39,154 input / 212 output tokens in 53.43 seconds including first-use FP8 kernel
compilation. No tools executed; eight regression tests passed. Full-workload
stability is unverified. Evidence: `~/.inference-manager/replays/fp8-retry-gcbrsc_r/`.

### 2026-10-07: return to isolation after full-request GPU loss

The faster configuration failed at 12:18:06 with Xid 79 during a 2,048-token
prefill chunk; Xid 154 requested reboot. After reboot, restored the default
variant's MTP/graphs/async/prefix-disabled overrides in both catalogs. NVFP4,
the patch stack, B12x cp.async and other isolation settings are unchanged.
The identical earlier reconstructed continuation completed in 21.42 seconds;
no tools were executed. Eight patch/replay regression tests passed. This short
success does not establish stability of the full task or identify the cause.
Evidence: `~/.inference-manager/replays/isolation-retry-86csmvgc/`.

### 2026-10-07: faster MTP3 follow-up configuration

The default `qwen3.8:27b-quasar-pruned@mtp3` now enables MTP with three draft
tokens and inherits async scheduling, prefix caching and PIECEWISE CUDA graphs
from the vLLM defaults. Repository and home catalogs match. Offloading,
FlashInfer autotuning, the experimental split-KV override and heavy diagnostics
remain off; the existing correctness patches and B12x cp.async selection remain.

Before loading: native NVFP4 writer/FA2/XQA numerical checks passed with shuffled
32-token pages; B12x small-M/partial-tile checks passed with exact allocations
and Compute Sanitizer reported zero errors. Patch regressions: 24 passed,
2 skipped. Model load and graph capture succeeded. Two identical bounded
requests each used 7,237 prompt tokens and produced 256 tokens in 3.77/3.39 s,
including prefill (not decode-only throughput). Logs confirm MTP acceptance
and prefix-cache reuse. This simple counting task is not representative of
long reasoning or evidence that the historical crash is fixed. The user will
run the full Open WebUI job from scratch next.
Evidence: `/tmp/inference-speed-test.gzOOmC/` (temporary test artifacts).

### 2026-10-07: post-reboot smoke and saved-continuation replay

The native #59791 writer and FA2/XQA numerical smoke tests passed on the RTX
5090, including the V-scale corruption negative control. Boot autoload exposed
a local adapter bug: recompiling the builder constructor lost its `__class__`
closure and raised `super(): __class__ cell not found`. The shared rewrite
helper now preserves lexical bindings in both shipped and home copies;
constructor/composition regression tests and the installed-runtime patch-stack
checks passed (24 passed, 2 skipped). A fresh model load then succeeded.

One reconstructed saved WebUI continuation completed: 39,154 prompt tokens,
208 generated tokens, 62.47 seconds including first-use FA2/XQA compilation.
It returned a tool call; no tool was executed and the original chat was not
modified. The saved file-write result was reused, with current terminal tools
and prompt; exact original injected context/sampling settings are unavailable.
GPU access remained healthy. System kernel journal access was unavailable to
this user, so this does not establish absence of Xids. Long-run stability and
the previously documented B12x inline-TMA coverage gap remain unresolved.
Private evidence: `~/.inference-manager/replays/test-20261007.oiB1SI/`.

### 2026-10-06: replace the umbrella adapter with complete #59791

`sm120/vllm_pr_59791` replaces the selected #46329 Qwen adapter and obsolete
optional XQA companion. [PR #59791](https://github.com/vllm-project/vllm/pull/59791)
at `9c24b335c6d912b35b3d3b3cdf0d1d5228268956` is ported as one unit: its native
linear-V-scale writer, head-major layout resolution, and model-dtype fa2/XQA
routing. Native sources/headers are vendored unchanged and built as one isolated
extension; no full vLLM rebuild or wheel edits. The checkpoint has no calibrated
`kv_cache_scheme`, so the old unrelated calibration override is unnecessary.
The old graph policy override is also removed; eager execution remains selected.

Other isolation settings stay unchanged: NVFP4 weights and KV, B12x cp.async;
MTP, offloading, prefix caching, split override, async and graphs disabled.
Existing #5176, TMA guards and planning fence remain selected. #59791 permits
native XQA decode where supported; it is not the previous forced FA2 decode.
Source/CPU and native compile/load tests precede GPU validation after reboot.
Independent reports on RTX 5060 Ti do not prove this RTX 5090 crash is fixed.

[FlashInfer #6024](https://github.com/flashinfer-ai/flashinfer/pull/6024) targets
NVFP4 V-scale shared-memory loading for head sizes 64/128, not this model's 256;
it is not added to this experiment. The B12x inline-TMA coverage gap documented
below remains unresolved; correcting the README does not fix that kernel path.

### 2026-10-06: vLLM 0.31.0 / FlashInfer 0.7.0.post1

The CUDA recipes and maintained patches now target this pair, with upstream
CuTe DSL 4.7.1 / QuACK 0.6.5 and no dependency overrides. Installed through
`inference-manager install vllm --version 0.31.0 --yes`.

- B12x revision 4 patches the renamed `_predicate_tiled_copy_rows`; the
  zero-stride row-mask bug remains in the new wheel. Exact-allocation GPU tests
  cover M=1/4/24/33/129, including a partial N tile: exact numerical results and
  zero Compute Sanitizer errors. TMA output stores remain; the bit85 inline
  descriptor coverage limitation below is unchanged.
- Split-KV now forwards the device to FlashInfer's architecture-aware guard.
  This override remains experimental and **disabled** in the default test.
  Upstream still reports corruption on SM120/121; symmetric heads alone are
  not proof that overriding its guard is safe.
- FlashInfer #5176 now includes `batch_prefill_paged.cuh`. Its complete JIT
  source overlay is selected before 0.7 copies host sources into generated
  directories. The XQA bit85 overlay composes with this relocated source tree.
- The Qwen GDN/MTP and SM120 replacements still match the actual dedented
  methods. Active and optional patch-stack import checks run against 0.31.
  DFlash is consolidated into its descriptive entrypoint, without the old
  0.28 implementation and 0.29 forwarding file.
- Retired the offload-group backports (#52771/#52807) and experimental PP2
  patch: the new source has the corresponding offload handling, PP1 draft
  config, input-based MTP embedding branch and SupportsPP declaration.
  Source regression checks retain these assertions; multi-GPU was not tested.

Model settings are unchanged: NVFP4 weights/KV, B12x cp.async and FlashInfer FA2;
MTP, offload, prefix caching, split override, async scheduling and graphs remain
disabled on the default isolation variant. Heavy value checks remain off.
Short regression tests do not establish long-request GPU stability.

### 2026-09-24: B12x cp.async row-bound regression

A filtered full-model Compute Sanitizer run identified an invalid 16-byte global
read in the native B12x cp.async loader: an activation with four rows was read at
row 32. `_predicate_cpasync_rows` used a zero stride for the row-group dimension
and populated only group zero, broadcasting that validity to later groups.
Selecting the experimental cp.async path exposed this latent FlashInfer bug.
This explains the immediate small-request failure, not the earlier long-run
GPU bus-loss failures on other execution paths.

Revision 3 gives each row group its own predicate and tests its actual global
row coordinate. The fix retains native tactics, math, TMA output stores and
synchronization; no forced operand swap, value scans or tensor recording is added.
The versioned kernel key prevents reusing the old loader. CPU and real-GPU
regression checks include exact allocations: Torch's caching allocator can hide
reads beyond a tensor when the address remains inside a larger CUDA allocation.
The uncorrected four-row reproducer produced 481 memcheck errors.

A separate coverage review found that the CuTe bit85 helper is not called by this
B12x kernel: its TMA descriptors are emitted inline. The existing symbol hook
must not be described as protecting this B12x execution path. The row-bound fix
is independent of that unresolved coverage gap.

### 2026-09-24: test workarounds without expensive diagnostics

The default variant keeps the CuTe bit85 guard and B12x cp.async loads, but no
longer selects `diagnostics/b12x_checks`; CUDA launch blocking is explicitly off.
The checker remains available for opt-in diagnosis. Its repeated static-scale
scans and synchronization made generation approximately 2 tokens/s. Startup
patch reporting remains enabled and does not perform per-token value checks.
NVFP4 KV, eager execution, disabled autotuning, and the existing MTP/offload/
prefix/split-KV settings remain unchanged to isolate this overhead removal.

B12x patch revision 2 preserves packed-K divisibility in its compile adapter
and rejects partial K tiles, noncompact operands and misaligned pointers. Three
small real-GPU GEMMs produced exact expected results and model startup passed.
However, a short completion with the checker and launch blocking off failed at
14:54:22 with CUDA illegal memory access. It surfaced asynchronously in layernorm,
which does not identify the originating kernel. The GPU remained visible after
the worker exited. These workarounds alone have not produced a stable configuration.

### 2026-09-23: targeted B12x diagnostic experiment

The default `qwen3.8:27b-quasar-pruned@mtp3` keeps NVFP4 KV and B12x weights,
with MTP, offloading, prefix caching and the split-KV override disabled.
CUDA launch blocking is on; eager execution and explicit no-async scheduling
disable graphs/compilation and async scheduling. No Compute Sanitizer or tensor
recording is enabled.

Three independently selectable pieces are prepared:

- `tma_descriptor_bit85/cutedsl`: local host-encoder forwarding hook using the
  existing NVIDIA/CUTLASS #3551 layout guard. Opt-in through
  `INFERENCE_MANAGER_B12X_TMA_BIT85=1`; only CuTe DSL 4.7.1 CUDA13 is reviewed.
  Its native runtime guard still has a <=13.1 driver cutoff. No driver or
  installed library is rewritten; helper and compiler caches are isolated.
- `nvfp4/b12x_cpasync`: local selection of the installed FlashInfer kernel's
  native cp.async data/scale loads. Output stores still use TMA. Separate tuning
  identity and compile keys prevent reuse of the normal TMA path's entries.
- `diagnostics/b12x_checks`: updated existing down-projection diagnostics,
  checking logical scale entries, buffer bounds/alignment and launch pointers,
  with synchronization/error stages and bounded failure-only metadata.

FlashInfer autotuning is disabled for this experiment because synthetic profiling
inputs are not suitable for these value checks. These are CPU/source-checked
changes, not proof of GPU correctness or a verified fix for Xid 79.

### 2026-09-22: vLLM 0.30.0 migration

Recipes now use vLLM 0.30.0 and FlashInfer 0.6.18.post1. Upstream pins
CuTe DSL 4.7.1 and QuACK 0.6.5 itself; the experimental
`compatibility/vllm_029_cutedsl_471` bundle is removed, with no dependency
overrides required. General patch compatibility checks remain enabled.

The default selection no longer includes `qwen/kv_offload_group_trimming`:
the #52771/#52807 changes are present in 0.30's scheduler. Its older-version
implementations remain available for older runtimes. The remaining selected
patches, including DFlash variants, pass CPU-only application against the
0.30 wheel; TMA source transforms pass against its FlashInfer/Triton sources.
This verifies source compatibility, not long-request GPU stability.

The default `qwen3.8:27b-quasar-pruned@mtp3` remains the crash-isolation
configuration despite its name: MTP, KV offloading, prefix caching and the
split-KV override are disabled. B12x weights, NVFP4 KV, FlashInfer attention,
async scheduling and PIECEWISE graphs are unchanged.

### 2026-09-17: PR-level grouping; functional split withdrawn

The selectable SM120 entrypoint is now
`sm120/vllm_pr_46329/patch_vllm_pr_46329.py`. Its reader/routing, BF16 I/O,
linear-scale writer, calibration validation, graph capabilities and worker layout
config context apply together. There are no independent writer/calibration/graph
entrypoints. Selecting `sm120/` discovers the same single PR group.

| Origin | Disposition and exact scope |
| --- | --- |
| [vLLM #46329](https://github.com/vllm-project/vllm/pull/46329), reviewed head `40c9a82e0e878c4a21e0b2310c32db43420f46f0` | One atomic port for the existing `qwen3_5_text` workload, head size <=256, exact `nvfp4`, vLLM 0.29.0 / FlashInfer 0.6.18. All currently ported parts are enabled together. Not a claim of a complete general-purpose Gemma PR port. Other model types, wide heads and quantized KV-sharing are rejected rather than silently using incomplete support. |
| [vLLM #50288](https://github.com/vllm-project/vllm/pull/50288), reviewed head `8275b36b9e734d8437893707aa79d216dfb1711c`, closed | The historical GDN routing fragment is incomplete relative to this large umbrella PR. Preserved in `_deferred/vllm_pr_50288.py`, without compatibility metadata or an `apply()` entrypoint; it cannot be selected. Shared NVFP4 work is owned only by #46329. |
| Local GDN output-buffer reuse | Separate `_deferred/local_gdn_output.py`; not attributed to #50288 and not selectable. |
| Header repacking optimization | Separate `_deferred/local_prefill_repack.py` plus the unchanged patch asset. Provenance remains unverified; not selectable and not a requirement of #46329. |

The #46329 writer adapts the upstream C++ linear-V-scale change through the
shipped FlashInfer slot-mapping writer. This was already the correct V-scale
layout, not a missing #50084 fix. The upstream worker layout RPC context change
was missing locally and is now included in the same group. The stricter LBHNC
check rejects other HND-named layouts with incompatible packed storage.

Repository models/defaults now select the atomic PR group. `@test` still disables
MTP, offloading, prefix caching, async scheduling, graphs, split-KV override and
sanitizer instrumentation. Enabling the PR's graph capability hook does not turn
on graphs under `enforce-eager`.

This correction is staged in the repository, not deployed to the active home
configuration: editing its patch fingerprint while a request runs would invalidate
its loaded identity. Install Models and Monkey patches together after the request;
the bundled updater backs up and retires exact known copies of the mistaken
split files, including receipt-less installations, while preserving custom edits.
The manager must then be reloaded to apply the new group. No runtime restart or
FlashInfer header mutation is performed by this correction or its tests.

The header in the current minimal runtime was previously restored to pristine
0.6.18 (`f93cbea96e3a723254c15f5a52d6dd4c13e3892e88eb9b9fed1c0c0048c7d710`).
For any other runtime with the old persistent repack installed, deselecting it
alone does not undo its header/JIT artifacts; restore or reinstall that runtime
before calling it a stock-header baseline.

### 2026-09-15: standalone split-KV override; other work kept separate

`nvfp4/nvfp4_split_kv` now owns the FlashInfer #4993 shape-scoped planner override,
selected explicitly in the shipped vLLM defaults. Its compatibility is exactly
vLLM 0.29.0 / FlashInfer 0.6.18. The SM120 adapter revision is now 3: it retains
FA2/cache-writer support but no longer installs this performance override itself.
Update both Models and Monkey patches together through the installer. A backend
reinstall is not required for this Python patch change on the pinned runtime.
The startup log identifies the override; it permits splitting, rather than
forcing a particular split count or ignoring explicit caller disable requests.

Keep these investigations distinct rather than importing the umbrella PR wholesale:

| Work | Scope and disposition |
| --- | --- |
| [vLLM #46329](https://github.com/vllm-project/vllm/pull/46329/files) umbrella | Existing `sm120/nvfp4_kv_sm120` retains FA2 routing, HND layout, NVFP4 validation and the local FlashInfer writer adaptation. Its FP8-output-buffer bypass is already present. No wholesale PR replacement. |
| [FlashInfer #4993](https://github.com/flashinfer-ai/flashinfer/pull/4993) split-KV | Standalone selected patch. Symmetric <=256 only; wider/asymmetric/unknown shapes and caller disables retain their guards. |
| #46329 Gemma-specific VO-split and multimodal masking | Separate model-specific work; not added to the symmetric-head Qwen path in this change. |
| [vLLM #52771](https://github.com/vllm-project/vllm/pull/52771) offload hits/tails | Existing three-part backport retained, distinct from attention planning. |
| [vLLM #52807](https://github.com/vllm-project/vllm/pull/52807) sparse load boundary | Existing additional safety backport retained in the offload adapter; not a split-KV fix. |
| [vLLM #54288](https://github.com/vllm-project/vllm/pull/54288) terminal sampled KV slot | Separate deferred candidate; default prompt-only offload avoids its trigger. Revisit before enabling generated-token offloading. |
| Workspace ownership and GDN/MTP bounds | Existing focused patches retained; no new unverified execution edits. |

Graph work is excluded. This separation changes no sampling, model selection,
MTP depth, context limit, CUDA toolchain or installed environment. Source-only
tests cover both native 0.6.18 planners, version selection, public patch loading,
shape/dtype/platform guards and idempotence; GPU replay/throughput validation is
still required. Home configuration and the running service are not updated here.

### 2026-09-15: descriptive names for unchanged implementations

Seven unchanged fixes now use their descriptive `patch_<name>.py` entrypoints
directly, with vLLM 0.29.0 compatibility metadata. Their redundant `patch_v029.py`
delegates were removed; no execution code or patch ordering changed. SM120,
DFlash2 and offload-group trimming retain separate version adapters because
their implementations differ. This cleanup is repository-only while the active
request is running; the home patch tree has not been changed.

### 2026-09-15: split-KV backport and execution-patch review

Originally the SM120 patch's 0.29 variant (revision 2) backported the shape restriction from
(FlashInfer) [#4993](https://github.com/flashinfer-ai/flashinfer/pull/4993), commit
`3baba26f41ac6fec30cbe20dc525954123e4f4a0` (still unmerged at review).
The override now lives in the standalone patch above. FlashInfer 0.6.18 otherwise forces split-KV off for all NVFP4 FA2 prefill plans,
including MTP verification. The backport permits symmetric head dimensions up to
256, retaining the guard for asymmetric, wider, or unknown shapes. Both paged and
ragged planners, including their legacy `begin_forward` aliases, are covered.
Explicit `disable_split_kv=True` still wins. The local adaptation changes only
SM120 behavior; other GPUs retain their release behavior, and the 0.28 variant
is unchanged. No sampling, graph mode, context limit, or model selection changes.

Validation: `FLASHINFER_TEST_SOURCE=/path/to/flashinfer/prefill.py pytest -q
tests/test_nvfp4_split_kv.py` checks shape/dtype/platform guards, explicit disable,
version selection, idempotence, all-or-nothing planner rewriting, and the exact
installed 0.6.18 planner source. These tests do not import FlashInfer or initialize
CUDA. Upstream reports matching Qwen3.8-27B/MTP3/RTX 5090 performance and numerical
tests; local GPU correctness, prefix/offload replay, and throughput tests remain
pending. The repository backport is staged only: do not update the active home
patches or restart the service while its request is running.

Review of the six patch groups selected by the current MTP3 model:

| Patch | Execution review / decision |
| --- | --- |
| `sm120` | Keep FA2 routing, packed cache writer/layout, KV validation and GDN prefill adaptation. Add only the scoped split-KV change above. |
| `qwen/kv_offload_group_trimming` | The four targeted old source patterns remain in installed 0.29. The running journal confirms the drafter-group backport executed. Keep. |
| `qwen/qwen_mtp_shared_weights` | Upstream still allocates embedding/head before V2 shares them; this patch avoids duplicate startup allocation for the configured shared-weight model. Keep. |
| `qwen/qwen_gdn_mtp_bounds` | V2 still uses the metadata, causal-convolution and state-copy guards. Its new `fused_gdn_decode_post_conv_mtp` CUDA kernel is not covered by the patched Triton recurrent kernels; porting the patch is not proof of coverage of every new V2 kernel. No new defect demonstrated. Keep existing guards. |
| `nvfp4/flashinfer_plan_workspace_fence` | Keep last-applied ordering and pinned planner-workspace ownership protection. It can add synchronization cost but was already present in the faster runtime; no evidence it is redundant. |
| `offloading` | Upstream now unlinks shared mappings after worker synchronization. Our cleanup still covers historical files and early startup remnants; it runs at allocation, not per token. Keep owner/age/lease protections. |

The loader selects one compatible variant per directory and fails on unmatched
source rewrites. Worker imports apply the configured stack. DFlash, XQA and PP2
experiments are not selected for this MTP3 model. This review is source/log
inspection, not a new GPU validation of those patches.

Separate graph limitation: V2 maps `PIECEWISE` to no graph replay for later MTP
draft steps. Our native FA2 patch advertises only single-token full-graph support;
forcing a FULL mode gets downgraded for MTP verification. Do not bypass that
capability check or combine an unvalidated graph change with this split-KV fix.

### 2026-09-15: CUDA 0.29 compatibility

- CUDA recipes: [vLLM 0.29.0](https://github.com/vllm-project/vllm/releases/tag/v0.29.0),
  FlashInfer 0.6.18; SM120 retains Torch 2.13.0+cu130 and CUDA compiler/headers 13.0.3.0.
- Automatic upstream runner selection, normally V2; no forced V1 fallback.
- All ten patch directories have exact 0.29 alternatives. SM120 now uses the
  resolved KV-cache layout API; the unchanged FA2 header backport has verified
  before/after hashes for FlashInfer 0.6.18. DFlash2 adapts its embedding padding
  and noncausal prefill hooks to the new source. Other hooks still match.
- Checked patch application and CPU padding behavior against the published wheels.
  This is not a GPU replay or proof that the Xid 79 failure is fixed.
- The historical upstream issue statuses below have not been re-audited.

### 2026-09-15: CPU-offload backports

`qwen/kv_offload_group_trimming` is now selected by the shared backend defaults.
Its 0.29 variant (revision 2) includes all three changes from upstream
[#52771](https://github.com/vllm-project/vllm/pull/52771): remove the all-groups
drafter fallback, allow the finished-request tail to become storable, and widen
lookup for every speculative group. It also backports
[#52807](https://github.com/vllm-project/vllm/pull/52807): start the sparse-group
load-boundary scan at the computed offset, retaining the alignment assertion.
Both fixes are merged upstream but absent from the published 0.29 scheduler.
The 0.28 variant remains lookup-only. No runner or sampling settings changed.

Validation: `VLLM_OFFLOAD_TEST_SOURCE=/path/to/v0.29/scheduler.py pytest -q
tests/test_offload_group_trimming.py` runs CPU-only native-source regressions
for classification, finished/running tails, sparse partial loads and lookup
boundaries. GPU replay remains outstanding; this does not prove Xid 79 is fixed.
The separate final-sampled-token fix #54288 is not included: the catalog retains
the upstream `offload_prompt_only=true` default that avoids its trigger.

### Previous upstream issue audit

- 2026-09-03
- Target: official vLLM [`v0.28.0` (`2cf0a6915`)](https://github.com/vllm-project/vllm/releases/tag/v0.28.0), CUDA 13 wheel
- Pins: Torch `2.13.0+cu130`, FlashInfer `0.6.16.post3`
- `(NVFP4-vLLM)` branch used only as patch source: local `runtime-v0.28-nvfp4` at
  `c033bb797`, cherry-picked from
  [`ch2lab/vllm@8275b36b9`](https://github.com/ch2lab/vllm/commit/8275b36b9e734d8437893707aa79d216dfb1711c)

## Forced option

| Option | Purpose / upstream relation |
| --- | --- |
| `attention-backend: FLASHINFER` | `(vLLM)` SM120 NVFP4 KV issue [#49011](https://github.com/vllm-project/vllm/issues/49011) **open**; PRs [#46329](https://github.com/vllm-project/vllm/pull/46329) and [#50288](https://github.com/vllm-project/vllm/pull/50288) **open**. `(vLLM)` NVFP4 XQA PR [#53543](https://github.com/vllm-project/vllm/pull/53543) **open**. `(local)` Force the working FlashInfer path. |

## Local fixes

| Fix | Source | Purpose / issues | Relation to upstream |
| --- | --- | --- | --- |
| `nvfp4_kv_sm120` | `(vLLM + local)` | `(vLLM)` SM120 NVFP4 KV issue [#49011](https://github.com/vllm-project/vllm/issues/49011) **open**. | `(vLLM)` PRs [#46329](https://github.com/vllm-project/vllm/pull/46329) + [#50288](https://github.com/vllm-project/vllm/pull/50288) **open**. `(local)` Use FlashInfer's shipped registered writer with separate data/scales; exact `nvfp4` only. No custom vLLM `.cu`/library. |
| `qwen_mtp_shared_weights` | `(vLLM)` | Avoid duplicate Qwen MTP backbone allocation. | `(vLLM, PR-only)` [#44644](https://github.com/vllm-project/vllm/pull/44644) **open**. |
| `qwen_gdn_mtp_bounds` | `(vLLM)` | Prevent invalid/stale GDN speculative-state access. | `(vLLM, PR-only)` [#50021](https://github.com/vllm-project/vllm/pull/50021) and [#51508](https://github.com/vllm-project/vllm/pull/51508) **open**. |
| `dflash2` | `(vLLM)` | DFlash2 warmup IDs/buffers and non-causal NVFP4 prefill. | `(vLLM, PR-only)` [#53977](https://github.com/vllm-project/vllm/pull/53977), [#53978](https://github.com/vllm-project/vllm/pull/53978), [#53979](https://github.com/vllm-project/vllm/pull/53979) **open**. |
| `dflash_quantized_draft` | `(local)` | Quantized context-KV otherwise bypasses quantized QKV modules. | `(local)` Quantized projection, packed mapping, and draft backend selection; no upstream issue yet. |
| `kv_offload_group_trimming` | `(vLLM)` | Prevent repeated speculative prefix cuts across full-attention cache groups. | `(vLLM, PR-only lookup subset)` [PR #52771](https://github.com/vllm-project/vllm/pull/52771) by `kamb-code` **open**; exact same lookup-condition change, verified 2026-09-05 at head `d07276767189ab89a205ab35cca44856476ef802`. The PR's drafter-group fallback and finish-time store changes are not included or validated here. Enabled for Quasar Pruned DFlash2; see `SPEEDUP_PLAN.md` for results and remaining sparse-window/eviction checks. |
| `flashinfer_plan_workspace_fence` | `(local)` | Solved our MTP4 planning-workspace reuse crash. Related `(vLLM)` XQA issue [#49010](https://github.com/vllm-project/vllm/issues/49010) **open** and PR [#49891](https://github.com/vllm-project/vllm/pull/49891) **open**. | `(local)` vLLM protects its planner inputs, but standard FlashInfer decode/prefill does not protect its private pinned workspace. Direct XQA can bypass native planning. `(FlashInfer)` [#4697](https://github.com/flashinfer-ai/flashinfer/pull/4697) **merged after 0.28**, but covers MLA, not this GQA path. Remove only after equivalent upstream ownership plus a passing fence-off regression. |
| `nvfp4_xqa_decode` | `(NVFP4-vLLM + vLLM + local)` | Optional NVFP4 XQA experiment; disabled. | `(NVFP4-vLLM)` XQA portion of [`8275b36b9`](https://github.com/ch2lab/vllm/commit/8275b36b9e734d8437893707aa79d216dfb1711c), overlapping the first commit of `(vLLM)` [#53543](https://github.com/vllm-project/vllm/pull/53543) **open**. `(local)` Correct packed-data plus separate-scale arguments. |
| `qwen_mtp_pp2` | `(NVFP4-vLLM)` | Optional synchronous Qwen PP2/TP1/MTP2 experiment; disabled. | `(NVFP4-vLLM)` local `c033bb797`, cherry-picked from [`8275b36b9`](https://github.com/ch2lab/vllm/commit/8275b36b9e734d8437893707aa79d216dfb1711c). Related `(vLLM)` MTP+PP PR [#46994](https://github.com/vllm-project/vllm/pull/46994) **open**. Scope: reduced fail-closed subset; no async transport, token rewriting, debug code, or quantized PP embedding. |
Remove a fix only when equivalent code is in the installed release and its
patch-off regression passes.
