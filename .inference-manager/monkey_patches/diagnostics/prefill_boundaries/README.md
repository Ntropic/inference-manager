# Prefill boundary diagnostic

Local diagnostic for vLLM 0.31.0 / FlashInfer 0.7.0.post1, not an upstream fix.
`INFERENCE_MANAGER_PREFILL_BOUNDARY_MARKER` must name a file that does not exist
during model startup and request 1. The replay runner creates it just before
sending captured request 2. Only scheduler steps containing prefill activate
checkpoints; decode and the long first request are left unsynchronized.

Checks bracket model execution, cache-block zeroing, FlashInfer metadata planning,
FlashInfer attention forward, GDN core and GDN prefill. `before-sync` followed by
`enter` establishes a clean entry; `after-sync` followed by `complete` establishes
completion. A missing completion identifies a boundary, not necessarily the
origin of earlier memory corruption. Synchronization can suppress timing races.
Only operation labels, request IDs and token counts are logged; no tensors or
request content. Version 2 additionally brackets the FlashInfer prefill wrapper
and its cached module's `paged_run`, checking query finiteness, tensor storage
spans, sequence pointers and page-index bounds before launch. It prints small
shape/stride/address/plan summaries, not tensor contents. It does not validate
every KV value or the addresses computed internally by the CUDA kernel; it is
not a substitute for Compute Sanitizer.

The marker remains after a run. Use a fresh nonexistent marker for another run;
do not enable it before the long first request. The model variant uses
`inherit_monkey_patches: false` to avoid re-enabling correctness patches.

## Bounded operation replay

Version 5 optionally uses `INFERENCE_MANAGER_PREFILL_SNAPSHOT` as a private
snapshot destination. With the request-2 marker active, capture begins at 32,768
computed tokens. Only the current `paged_run` arguments are held in CPU memory,
with a hard 2 GiB payload limit. The first successful eligible operation is saved
as a baseline; an exception from a later operation or its completion sync replaces
it with that operation's pre-launch inputs. There are no per-iteration disk dumps.
Atomic replacement temporarily needs space for both the old and new snapshot.

The snapshot contains sensitive KV data: keep it private. Storage sharing,
strides, planner workspaces and module-factory arguments are preserved, but GPU
addresses, previous execution history and timing are not. A successful isolated
replay therefore does not rule out a history-dependent bug. The snapshot's `error`
field distinguishes a successful baseline from a captured failing operation.

Use the runtime Python to run `tools/replay_paged_snapshot.py SNAPSHOT`, optionally
under Compute Sanitizer with the `BatchPrefillWithPagedKVCacheKernel` filter.
The full-model capture run must not use Compute Sanitizer or launch calibration.
