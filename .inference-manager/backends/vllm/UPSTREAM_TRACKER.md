# vLLM upstream tracker

This tracker records backend options and patches required by upstream bugs or
missing features. It lives beside the active vLLM plugin's code and catalogs in
`~/.inference-manager/backends/vllm/`; the repository provides the same layout under
`.inference-manager/backends/vllm/`. Installation adds missing files and preserves
local edits and existing catalogs.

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
