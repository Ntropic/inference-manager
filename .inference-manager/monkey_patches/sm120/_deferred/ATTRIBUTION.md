# Attribution

This directory is retained source material, not an enabled patch bundle.

- `vllm_pr_50288.py`: incomplete GDN-routing port of
  [vLLM PR #50288](https://github.com/vllm-project/vllm/pull/50288), reviewed head
  `8275b36b9e734d8437893707aa79d216dfb1711c`.
  Copyright contributors to the vLLM project.
- `flashinfer_sm120_prefill.patch`: modifications to FlashInfer
  `include/flashinfer/attention/prefill.cuh`.
  Copyright (c) 2023 by FlashInfer team.
  The exact upstream provenance of the repack optimization is unverified;
  it must not be presented as a verified port of vLLM #46329 or #50288.
- `local_prefill_repack.py` and `local_gdn_output.py`: local application and
  output-buffer adaptations. Their headers document why they remain deferred.

The vLLM/FlashInfer material is Apache-2.0 ([LICENSE](LICENSE)).
No `apply()` entrypoint is enabled here.

The cited upstream material retains its license; this does not relicense
inference-manager's GPL-3.0-only integration code.
