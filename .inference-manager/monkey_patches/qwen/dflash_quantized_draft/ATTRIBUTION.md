# Attribution

Source: vLLM 0.31.0,
[`qwen3_dflash.py`](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/models/qwen3_dflash.py).
Copyright contributors to the vLLM project. License: Apache-2.0 ([LICENSE](LICENSE)).

Modified by inference-manager: use configured quantized QKV modules for context-KV
projection, retain the unquantized fused path, and select the draft linear backend.
This is a local adaptation, not a claimed upstream PR backport.

The cited upstream material retains its license; this does not relicense
inference-manager's GPL-3.0-only integration code.
