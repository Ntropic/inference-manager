# GPU failure investigation tests

## General rules

- Keep all attempts in this file, grouped by investigation and read top to bottom.
- Put outstanding attempts last in each table; new investigations go at the bottom.
- Results: ✓ passed, ✗ failed, ○ incomplete/planned/missing. A pass is not proof of stability.
- Keep completed attempts and patch-set definitions unchanged; assign new IDs for new attempts or sets.
- After each completed table, summarize what we think we learned; revise that summary when later results clarify it.
- Curated observations below require explicit user approval to change.
- Keep notes blank unless something unusual or informative happened. List only enabled features under Other settings.

## Curated observations

Reserved for observations explicitly approved by the user. Do not add, edit or
remove observations here without their consent.

*None approved for inclusion yet.*

## Shared setup and patch sets

The PDL columns refer to the attention/B12x paths controlled by our patch,
not every kernel in the process. Table interpretations are provisional and
separate from the user-approved curated observations.

Recorded attempts below: RTX 5090, vLLM 0.31.0, FlashInfer 0.7.0.post1,
CuTe DSL 4.7.1, Quack 0.6.5; Qwen3.8 27B QUASAR pruned NVFP4 weights,
B12x linear backend, FlashInfer attention, FP8 KV, max context 262144,
batch-token limit 2048, max sequences 4, GPU utilization target 0.94.
Chunked prefill enabled; prefix caching, KV offloading, FlashInfer autotuning,
our split-KV override, launch blocking and heavy diagnostics disabled.

Patch sets are additive (e.g. ①②④). Revisions below are the logged patch
revisions, not independently verified historical source hashes. Never silently
change a set definition to describe newer code; assign a new number instead.
Paths are relative to `.inference-manager/monkey_patches/`.

- ①: `tma_descriptor_bit85/cutedsl` r1; `nvfp4/b12x_cpasync` r4;
  `nvfp4/flashinfer_plan_workspace_fence` r1.
- ②: `nvfp4/flashinfer_pdl_off` r1.
- ③: `nvfp4/flashinfer_pdl_off` r2. Historical source equivalence with r1
  has not been established.
- ④: `nvfp4/b12x_pdl_waits` r1, both entry and output waits.
- ⑥: `diagnostics/request_boundary_sync` r1; one engine-side device sync
  before the second new request, before runner state updates. No tensor captures.
- ⑤: `nvfp4/flashinfer_pr_5176` r2; `qwen/qwen_mtp_shared_weights` r1;
  `qwen/qwen_gdn_mtp_bounds` r2.
- ⑦: `tma_descriptor_bit85/cutedsl` r2; `tma_descriptor_bit85/triton` r2;
  `nvfp4/b12x_cpasync` r4; `nvfp4/flashinfer_plan_workspace_fence` r1.

Unless stated otherwise, replay is saved request 1 → request 2 on the same
backend, with the original ~0.661 s inter-request delay. Bodies are unchanged.
Request hashes (SHA-256):

- 1: `2ee73b15aa53f7132e24ba1f702f32105f7369261017a357dcdfafa743477cda`
- 2: `b02e5af1faa8aa45d789551014a9c577634b333ed694e5b2a7f8459c25882361`

## Reusable TMA coverage helper

`tools/audit_tma_coverage.py` is the read-only source inventory for the
bit-85 investigation. Run it after a runtime/library upgrade, or before a new
replay, to record candidate TMA constructors, device-side descriptor updates,
known adapter paths, source hashes, and opaque native binaries:

```bash
site_packages="$(find /home/vllm/.inference-manager/runtimes/vllm/versions \
  -type d -path '*/lib/python3.12/site-packages' -print -quit)"
python tools/audit_tma_coverage.py --site-packages "$site_packages" \
  > /tmp/inference-tma-coverage.json
```

The JSON is an inventory, not a runtime result: `runtime_coverage` remains
`unknown` unless a live path is separately observed. It does not import CUDA,
modify installed packages, launch a GPU, or inspect tensor contents. Compare
the recorded source hashes when versions change; mention meaningful differences
in the relevant attempt's Notes, but do not add them to Curated observations
without approval.

For a live replay, `INFERENCE_MANAGER_TMA_COVERAGE=1` enables bounded counters
from the selected bit-85 patch. They report intercepted host calls, corrections,
and observed inline CuTe TMA operations at powers of two (maximum 21 lines per
translation unit). They do not synchronize, dump memory, or prove that an
unobserved/precompiled path is safe. Keep the helper and counter output with the
attempt artifacts when a replay is actually run.

## PDL isolation — 2026-10-12

| Attempt | Attention<br>PDL | B12x<br>PDL | Async | CUDA<br>graphs | Patches | Other settings | Result | Notes |
|---|---|---|---|---|---|---|---|---|
| 001 | Off | Off | Off | Off | ①② | Eager | ✓ | |
| 002 | On | Off | Off | Off | ①③ | Eager | ✓ | |
| 003 | Off | On | Off | Off | ①③ | Eager | ✗ | |

**Interpretation (updated 2026-10-14):** Initially implicated B12x PDL. Attempt 009 later failed with both targeted PDL paths off, so these passes do not establish PDL as the sole cause.

## Targeted B12x waits — 2026-10-13

| Attempt | Attention<br>PDL | B12x<br>PDL | Async | CUDA<br>graphs | Patches | Other settings | Result | Notes |
|---|---|---|---|---|---|---|---|---|
| 005 | Off | On | On | Piecewise | ①③④⑤ | MTP3, compile | ✗ | |
| 004 | Off | On | Off | Off | ①③④ | Eager | ○ | Request 1 completed; backend replacement interrupted the test before request 2. |

**Interim interpretation (2026-10-14):** Waits did not prevent the faster run from failing. The minimal wait configuration remains untested through request 2 (004).

## Async / graph interaction — 2026-10-13

| Attempt | Attention<br>PDL | B12x<br>PDL | Async | CUDA<br>graphs | Patches | Other settings | Result | Notes |
|---|---|---|---|---|---|---|---|---|
| 006 | Off | Off | On | Piecewise | ①③⑤ | MTP3, compile | ✗ | |
| 007 | Off | Off | Off | Piecewise | ①③⑤ | MTP3, compile | ✓ | |
| 008 | Off | Off | On | Off | ①③⑤ | MTP3, compile | ✗ | |

**Interpretation (updated 2026-10-14):** Async-off passed once; graphs-off did not prevent failure. Attempt 009 subsequently failed with async also off, weakening a claim that async is necessary.

## Minimal baseline repeat — 2026-10-14

| Attempt | Attention<br>PDL | B12x<br>PDL | Async | CUDA<br>graphs | Patches | Other settings | Result | Notes |
|---|---|---|---|---|---|---|---|---|
| 009 | Off | Off | Off | Off | ①③ | Eager | ✗ | |

**Interpretation (2026-10-14):** The minimal PDL-off baseline is not reliably passing. Patch revision differs from 001; source equivalence is unresolved.

## Request-history isolation — 2026-10-14

Request 2 alone on a fresh backend; request 1 was not executed.

| Attempt | Attention<br>PDL | B12x<br>PDL | Async | CUDA<br>graphs | Patches | Other settings | Result | Notes |
|---|---|---|---|---|---|---|---|---|
| 010 | Off | Off | Off | Off | ①③ | Eager | ✓ | Repeated an already explored standalone-request test. |

**Interpretation (2026-10-14):** Request 2 can complete on a fresh backend. This supports testing prior execution or transition effects, but does not prove a race; the standalone test duplicated earlier work.

Earlier investigations are not yet inventoried here; their absence is not a
missing-result claim. Startup-only failures before any request was sent are
not counted as GPU test attempts.

## Request-boundary synchronization — 2026-10-14

Original pair 1 → 2, unchanged bodies and nominal delay. One device sync in the
engine before executing the second new request; any wait adds to effective delay.

| Attempt | Attention<br>PDL | B12x<br>PDL | Async | CUDA<br>graphs | Patches | Other settings | Result | Notes |
|---|---|---|---|---|---|---|---|---|
| 011 | Off | Off | Off | Off | ①③⑥ | Eager | ✗ | Boundary sync completed; request 2 failed about 8 seconds after starting. |

**Interpretation (2026-10-15):** Waiting for prior GPU work at the request boundary did not prevent the failure. This does not exclude retained corrupted state or a race within request 2.

## TMA constructor coverage — staged 2026-10-15

Original full pair, unchanged bodies. Same minimal settings and boundary sync;
add Triton tiled/im2col protection and bounded host coverage counters. CuTe's host
hook does not establish coverage of inline B12x descriptors. Confirm the loaded
driver before running; a driver update would be an additional changed variable.
CPU/source checks are not GPU replay results. No restart or replay performed yet.

| Attempt | Attention<br>PDL | B12x<br>PDL | Async | CUDA<br>graphs | Patches | Other settings | Result | Notes |
|---|---|---|---|---|---|---|---|---|
| 012 | Off | Off | Off | Off | ⑦③⑥ | Eager | ○ | |

## Upstream 0.32 patch-free comparison — 2026-10-18

vLLM 0.32.0, CuTe DSL 4.8.0, FlashInfer 0.7.0.post1, driver 615.78.08.
Full unchanged saved pair 1 → 2; FP8 KV, B12x weights, FlashInfer attention.
No monkey patches or diagnostics; MTP, async, graphs, prefix caching and
offloading disabled. PDL follows upstream defaults, not the old PDL-off baseline.

| Attempt | Attention<br>PDL | B12x<br>PDL | Async | CUDA<br>graphs | Patches | Other settings | Result | Notes |
|---|---|---|---|---|---|---|---|---|
| 013 | Default | Default | Off | Off | — | Eager | ✗ | Request 1 completed; request 2 failed after 7.8 s. CUDA failure reported at native RMSNorm; GPU inaccessible. |

## Successful October 17 baseline migrated to 0.32 — 2026-10-18

Full unchanged request 1 → 2. FP8 KV, no MTP, async, graphs, prefix cache,
KV offload or diagnostics. Same runtime versions as attempt 013.
⑧: CuTe/Triton bit85 guards, B12x cp.async, FlashInfer PR5176,
stale-shm cleanup, Qwen shared weights/GDN bounds, plan-workspace fence,
and PDL-off, adapted for 0.32. Split-KV patch selected but disabled.
The obsolete PR59791 backport is replaced by native upstream support.

| Attempt | Attention<br>PDL | B12x<br>PDL | Async | CUDA<br>graphs | Patches | Other settings | Result | Notes |
|---|---|---|---|---|---|---|---|---|
| 014 | Off | Off | Off | Off | ⑧ | Eager | ○ | |

## PDL-only AB from migrated baseline — 2026-10-18

Attempt 015 differs from successful attempt 014 only by removing the
`flashinfer_pdl_off` patch and its environment setting. PDL therefore uses
the upstream default for both attention and B12x; all other ⑧ patches and
execution settings remain fixed.

| Attempt | Attention<br>PDL | B12x<br>PDL | Async | CUDA<br>graphs | Patches | Other settings | Result | Notes |
|---|---|---|---|---|---|---|---|---|
| 015 | Default | Default | Off | Off | ⑧ − PDL-off | Eager | ○ | |
