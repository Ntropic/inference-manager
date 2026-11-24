"""PR-only runtime port of vLLM #44644 for the supported release."""
from __future__ import annotations

from collections.abc import Iterable
from functools import wraps


NAME = "qwen_mtp_shared_weights"
PATCH_VERSION = "2"
TARGET_PACKAGES = {"vllm": "0.34.0rc1.dev1205+g8d5e012ab"}


# audit: purpose=patch.apply; effects=state; role=callback
def apply() -> None:
    import vllm.model_executor.models.qwen3_5_mtp as module
    from vllm.distributed import get_pp_group
    from vllm.model_executor.models.utils import PPMissingLayer

    cls = module.Qwen3_5MTP
    if getattr(cls, "_inference_manager_shared_weights", False):
        return
    original_init = cls.__init__
    original_load_weights = cls.load_weights
    original_embedding = module.VocabParallelEmbedding
    original_lm_head = module.ParallelLMHead

    class MissingSharedLayer(PPMissingLayer):
        # audit: purpose=patch.transform; effects=pure; role=callback
        def tie_weights(self, embed_tokens):
            return embed_tokens

    # audit: purpose=patch.transform; effects=state,gpu,unknown; role=callback
    @wraps(original_init)
    def init(self, *args, **kwargs):
        config = kwargs["vllm_config"].model_config.hf_text_config
        shared = (
            not getattr(config, "mtp_use_dedicated_embeddings", True)
            and get_pp_group().world_size == 1
        )
        if shared:
            # ponytail: module-global swap assumes single-threaded model init; add a lock for concurrent loads.
            module.VocabParallelEmbedding = module.ParallelLMHead = MissingSharedLayer
        try:
            original_init(self, *args, **kwargs)
        finally:
            module.VocabParallelEmbedding = original_embedding
            module.ParallelLMHead = original_lm_head
        self.model._inference_manager_shared_weights = shared

    # audit: purpose=patch.transform; effects=state,gpu,unknown; role=callback
    def load_weights(self, weights: Iterable):
        if getattr(self.model, "_inference_manager_shared_weights", False):
            weights = (
                (name, weight)
                for name, weight in weights
                if "embed_tokens" not in name and "lm_head" not in name
            )
        return original_load_weights(self, weights)

    cls.__init__ = init
    cls.load_weights = load_weights
    cls._inference_manager_shared_weights = True
