"""Runtime-only DFlash2 fixes not shipped by vLLM 0.28.0.

PR #52816 is already in the wheel.  This applies only PRs #53977, #53978,
and #53979: safe warmup ids and the SM120 FA2 non-causal NVFP4 path.
"""

from __future__ import annotations

from functools import partial, wraps

from ..._rewrite import rewrite_function


NAME = "dflash2"
_rewrite = partial(rewrite_function, name=NAME, unwrap=True)
PATCH_VERSION = "1"
TARGET_PACKAGES = {"vllm": "0.28.0"}
_MARKER = "_inference_manager_dflash2_followups"


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=internal
def _patch_tp1_embedding() -> None:
    import vllm.model_executor.layers.vocab_parallel_embedding as module

    cls = module.VocabParallelEmbedding
    cls.forward = _rewrite(
        cls.forward,
        [
            (
                "    else:\n        masked_input = input_\n",
                "    else:\n"
                "        input_mask = (input_ < 0) | (\n"
                "            input_ >= self.num_embeddings_per_partition\n"
                "        )\n"
                "        masked_input = input_.masked_fill(input_mask, 0)\n",
                1,
            ),
            (
                "    # Mask the output embedding.\n"
                "    if self.tp_size > 1:\n"
                "        output_parallel.masked_fill_(input_mask.unsqueeze(-1), 0)\n"
                "        # Reduce across all the model parallel GPUs.\n"
                "        return tensor_model_parallel_all_reduce(output_parallel)\n"
                "    return output_parallel\n",
                "    # Invalid speculative padding rows do not contribute.\n"
                "    output_parallel.masked_fill_(input_mask.unsqueeze(-1), 0)\n"
                "    if self.tp_size > 1:\n"
                "        return tensor_model_parallel_all_reduce(output_parallel)\n"
                "    return output_parallel\n",
                1,
            ),
        ],
    )


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=internal
def _patch_warmup_embedding() -> None:
    import torch
    import vllm.v1.worker.gpu.spec_decode.dflash.speculator as module

    cls = module.DFlashSpeculator
    original_init = cls.__init__

    # audit: purpose=patch.transform; effects=state,gpu,unknown; role=callback
    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # Persistent address: safe for CUDA graph capture.
        self.inputs_embeds = torch.empty_like(self.hidden_states)

    cls.__init__ = init
    cls._run_model = _rewrite(
        cls._run_model,
        [
            (
                "    batch_descriptor = BatchDescriptor(num_tokens=num_tokens)\n",
                "    batch_descriptor = BatchDescriptor(num_tokens=num_tokens)\n"
                "    input_ids = self.input_buffers.input_ids[:num_tokens]\n"
                "    self.inputs_embeds[:num_tokens].copy_(\n"
                "        self.model.embed_input_ids(input_ids)\n"
                "    )\n",
                1,
            ),
            (
                "            input_ids=self.input_buffers.input_ids[:num_tokens],",
                "            input_ids=None,",
                1,
            ),
            (
                "            inputs_embeds=None,",
                "            inputs_embeds=self.inputs_embeds[:num_tokens],",
                1,
            ),
        ],
    )


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=internal
def _patch_selector_gathers() -> None:
    import vllm.model_executor.models.qwen3_dflash2 as module

    module._score_edges = _rewrite(
        module._score_edges,
        [
            (
                "    successors = successor_table[candidate_ids]\n",
                "    vocab_size = successor_table.shape[0]\n"
                "    successors = successor_table[\n"
                "        candidate_ids.clamp(0, vocab_size - 1)\n"
                "    ]\n",
                1,
            ),
            (
                "    predecessors = predecessor_table[predecessor_ids]\n",
                "    predecessors = predecessor_table[\n"
                "        predecessor_ids.clamp(0, vocab_size - 1)\n"
                "    ]\n",
                1,
            ),
        ],
    )


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=internal
def _patch_noncausal_nvfp4() -> None:
    import vllm.v1.attention.backends.flashinfer as module

    cls = module.FlashInferMetadataBuilder
    cls._get_prefill_wrapper = _rewrite(
        cls._get_prefill_wrapper,
        [
            (
                "        if self.is_kvcache_nvfp4:\n",
                "        if self.is_kvcache_nvfp4 and not getattr(\n"
                '            self, "use_fa2_nvfp4_kv", False\n'
                "        ):\n",
                1,
            ),
            (
                "                    BatchPrefillWithPagedKVCacheWrapper(\n"
                "                        self._get_workspace_buffer(),\n"
                "                        get_kv_cache_layout(),\n"
                '                        backend="auto",\n'
                "                    )\n",
                "                    BatchPrefillWithPagedKVCacheWrapper(\n"
                "                        self._get_workspace_buffer(),\n"
                "                        get_kv_cache_layout(),\n"
                "                        backend=(\n"
                '                            "fa2"\n'
                '                            if getattr(self, "use_fa2_nvfp4_kv", False)\n'
                '                            else "auto"\n'
                "                        ),\n"
                "                    )\n",
                1,
            ),
        ],
    )


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=callback
def apply() -> None:
    import vllm.v1.worker.gpu.spec_decode.dflash.speculator as speculator

    if getattr(speculator.DFlashSpeculator, _MARKER, False):
        return
    _patch_tp1_embedding()
    _patch_warmup_embedding()
    _patch_selector_gathers()
    _patch_noncausal_nvfp4()
    setattr(speculator.DFlashSpeculator, _MARKER, True)
