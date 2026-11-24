# Attribution

Sources: FlashInfer 0.7.0.post1 `flashinfer/gemm/gemm_base.py` and
`gemm_mm_fp4_cute_dsl.py` (Copyright (c) 2024 / 2026 by FlashInfer team),
plus `kernels/dense_blockscaled_gemm_sm120_b12x.py`
(Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.).
See [FlashInfer](https://github.com/flashinfer-ai/flashinfer).

The runner/compiler portions use Apache-2.0 ([LICENSE](LICENSE)).
The B12x kernel and row-predicate portions use
BSD-3-Clause ([LICENSE-BSD-3-Clause](LICENSE-BSD-3-Clause)); the kernel identifies
its derivation from the CUTLASS dense block-scaled GEMM example.

Modified by inference-manager: select cp.async loads, validate shapes/alignment,
declare packed-K divisibility and predicate every copied row. Original kernels
are read from the installed package at runtime. This is a local experiment,
not a claimed upstream backport.

The cited upstream material retains its license; this does not relicense
inference-manager's GPL-3.0-only integration code.
