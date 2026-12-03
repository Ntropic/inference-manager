"""DFlash PRs #53977/#53978/#53979, adapted to vLLM 0.34.0rc1.dev1205+g8d5e012ab.

Safe warmup IDs, bounded selector gathers and noncausal SM120 FA2 NVFP4.
"""
from functools import partial, wraps
from ..._rewrite import rewrite_function

NAME = "dflash2"
_rewrite = partial(rewrite_function, name=NAME, unwrap=True)
PATCH_VERSION = "4"
TARGET_PACKAGES = {"vllm": "0.34.0rc1.dev1205+g8d5e012ab"}
_MARKER = "_inference_manager_dflash2_followups"


# audit: purpose=patch.transform; effects=state; role=internal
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


# audit: purpose=patch.transform; effects=state; role=internal
def _patch_selector_gathers() -> None:
    import vllm.model_executor.models.qwen3_dflash2 as module

    module._score_edges = _rewrite(
        module._score_edges,
        [
            (
                "    if candidate_ids.is_cuda:\n",
                "    vocab_size = min(predecessor_table.shape[0], successor_table.shape[0])\n"
                "    candidate_ids = candidate_ids.clamp(0, vocab_size - 1)\n"
                "    if candidate_ids.is_cuda:\n",
                1,
            ),
        ],
    )


# audit: purpose=patch.transform; effects=state; role=entrypoint
def apply():
    import vllm.model_executor.layers.vocab_parallel_embedding as embedding
    import vllm.v1.attention.backends.flashinfer as attention
    import vllm.v1.worker.gpu.spec_decode.dflash.speculator as speculator

    if getattr(speculator.DFlashSpeculator, _MARKER, False):
        return
    embedding.VocabParallelEmbedding.forward = _rewrite(
        embedding.VocabParallelEmbedding.forward,
        [("        return self.quant_method.embedding(self, input_.long())\n",
          "        invalid = (input_ < 0) | (input_ >= self.num_embeddings_per_partition)\n"
          "        output = self.quant_method.embedding(self, input_.masked_fill(invalid, 0).long())\n"
          "        return output.masked_fill(invalid.unsqueeze(-1), 0)\n", 1)],
    )
    _patch_warmup_embedding()
    _patch_selector_gathers()
    cls = attention.FlashInferMetadataBuilder
    cls._get_prefill_wrapper = _rewrite(
        cls._get_prefill_wrapper,
        [("        if self.is_kvcache_nvfp4:\n",
          '        if self.is_kvcache_nvfp4 and not self.nvfp4_fa2:\n', 1),
         ('                        backend="auto",\n                    )\n',
          '                        backend=("fa2" if self.nvfp4_fa2 else "auto"),\n                    )\n', 1)],
    )
    setattr(speculator.DFlashSpeculator, _MARKER, True)
