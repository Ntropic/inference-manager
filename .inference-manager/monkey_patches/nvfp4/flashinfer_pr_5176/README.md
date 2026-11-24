# FlashInfer PR #5176

Backports https://github.com/flashinfer-ai/flashinfer/pull/5176 (merged September
21, 2026) to FlashInfer 0.7.0.post1 with vLLM 0.31.0. The planner allocates and fills
the padding mask for graph plans independently of split-KV. All consumers are
updated: paged, ragged, POD and batch POD, including the separate
`batch_prefill_paged.cuh` consumer header. See [attribution](ATTRIBUTION.md)
and the accompanying [Apache-2.0 license](LICENSE).

Select after other native-source patches. Uses process-local source overlays,
an isolated JIT cache, and no AOT lookup; installed package sources stay intact.
Does not enable graphs, change splitting policy, or modify B12x kernels.
This is preventative graph-path coverage, not a verified fix for the observed
Xid 79; the current eager isolation test does not enable this patch.
