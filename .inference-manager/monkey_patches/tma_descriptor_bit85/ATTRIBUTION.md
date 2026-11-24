# Attribution

Source: NVIDIA CUTLASS
[PR #3551](https://github.com/NVIDIA/cutlass/pull/3551), commit `cdcf8d86daa9`,
`include/cute/arch/copy_sm90_desc.hpp`.
Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
License: BSD-3-Clause ([LICENSE](LICENSE)), not Apache-2.0.

Modified by inference-manager: `tma_bit85.h` is a C-compatible adaptation of
the contiguous-prefix check with no driver-version cutoff. The four child
adapters reuse this helper for CUTLASS, FlashInfer, Triton and CuTe DSL.
Their code and READMEs distinguish local adaptations from upstream fixes.

Calling or rewriting an installed backend does not relicense that backend.
This bundle does not redistribute the CuTe DSL runtime or its proprietary source.

The cited upstream material retains its license; this does not relicense
inference-manager's GPL-3.0-only integration code.
