# Attribution

Sources: [vLLM PR #50021](https://github.com/vllm-project/vllm/pull/50021)
and [PR #51508](https://github.com/vllm-project/vllm/pull/51508).
Copyright contributors to the vLLM project. License: Apache-2.0 ([LICENSE](LICENSE)).

Modified by inference-manager: bounded accepted-token/state lookups, invalid-row
handling, convolution/SSM state access and copy checks, adapted to vLLM 0.31.0.
The source replacements retain material from these upstream components:

- Flash Linear Attention: Copyright (c) 2023-2025, Songlin Yang, Yu Zhang.
  The vLLM fused recurrent/gating kernels preserve this original MIT attribution.
  See [LICENSE-MIT](LICENSE-MIT) and
  [source](https://github.com/fla-org/flash-linear-attention).
- causal-conv1d: the vLLM adaptation retains Copyright (c) 2024, Tri Dao.
  Original [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d)
  uses BSD-3-Clause, Copyright (c) 2022, the respective contributors, as shown by
  the AUTHORS file. See [LICENSE-BSD-3-Clause](LICENSE-BSD-3-Clause) and
  [AUTHORS](AUTHORS), retained from upstream.
- Mamba: Copyright (c) 2023, Tri Dao, Albert Gu; the vLLM adaptation retains
  Copyright (c) 2024, Tri Dao, Albert Gu. The
  [selective-state-update source](https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/ops/triton/selective_state_update.py)
  uses Apache-2.0 ([LICENSE](LICENSE)).

The cited upstream material retains its license; this does not relicense
inference-manager's GPL-3.0-only integration code.
