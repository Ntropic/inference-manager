# PR: https://github.com/vllm-project/vllm/pull/44644; deviation: v0.27.1 single-pipeline-stage runtime adaptation using temporary module-global constructor swaps.
from __future__ import annotations

from collections.abc import Iterable
from functools import wraps


def apply() -> None:
    import vllm.model_executor.models.qwen3_5_mtp as module

    cls = module.Qwen3_5MTP
    if getattr(cls, "_llm_control_shared_weights", False):
        return
    original_init = cls.__init__
    original_load_weights = cls.load_weights
    original_embedding = module.VocabParallelEmbedding
    original_lm_head = module.ParallelLMHead

    def missing_layer(*_args, **_kwargs):
        return module.PPMissingLayer()

    @wraps(original_init)
    def init(self, *args, **kwargs):
        config = kwargs["vllm_config"].model_config.hf_text_config
        shared = (
            not getattr(config, "mtp_use_dedicated_embeddings", True)
            and module.get_pp_group().world_size == 1
        )
        if shared:
            # ponytail: module-global swap assumes single-threaded model init; add a lock for concurrent loads.
            module.VocabParallelEmbedding = module.ParallelLMHead = missing_layer
        try:
            original_init(self, *args, **kwargs)
        finally:
            module.VocabParallelEmbedding = original_embedding
            module.ParallelLMHead = original_lm_head
        self.model._llm_control_shared_weights = shared

    def load_weights(self, weights: Iterable):
        if getattr(self.model, "_llm_control_shared_weights", False):
            weights = (
                (name, weight)
                for name, weight in weights
                if "embed_tokens" not in name and "lm_head" not in name
            )
        return original_load_weights(self, weights)

    cls.__init__ = init
    cls.load_weights = load_weights
    cls._llm_control_shared_weights = True
