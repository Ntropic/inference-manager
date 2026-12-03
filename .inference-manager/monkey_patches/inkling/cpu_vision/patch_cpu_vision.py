"""Allow Inkling2 to consume precomputed image embeddings."""
TARGET_PACKAGES = {"vllm": "0.34.0rc1.dev1205+g8d5e012ab", "transformers": "==5.23.0"}
DEPENDENCY_OVERRIDES = {"transformers": "==5.23.0"}
PATCH_VERSION = "1"


# audit: purpose=patch.transform; effects=state; role=entrypoint
def apply():
    import torch
    from vllm.models.inkling2 import processing
    from vllm.models.inkling2.nvidia.model import Inkling2ForConditionalGeneration
    from vllm.renderers import inkling_encoding
    from vllm.multimodal.inputs import MultiModalFieldConfig
    from vllm.multimodal.parse import ImageEmbeddingItems
    from vllm.multimodal.processing import PromptReplacement, PromptUpdateDetails

    cls = processing.Inkling2MultiModalProcessor
    if getattr(cls, "_im_cpu_vision", False):
        return
    inkling_encoding._IMAGE_PART_TYPES = inkling_encoding._IMAGE_PART_TYPES | {"image_embeds"}
    original_fields = cls._get_mm_fields_config
    original_dummy = cls.get_dummy_inputs
    original_embed = Inkling2ForConditionalGeneration.embed_multimodal

    # audit: purpose=patch.transform; effects=unknown; role=internal
    def dummy(self, seq_len, mm_counts, mm_options):
        result = original_dummy(self, seq_len, mm_counts, mm_options)
        if result.prompt:
            marker = self.info.get_tokenizer().convert_tokens_to_ids(processing.IMAGE_PLACEHOLDER)
            result.prompt = [marker] * len(result.prompt)
        return result

    # audit: purpose=patch.transform; effects=unknown; role=internal
    def fields(self, hf_inputs, hf_processor_mm_kwargs):
        result = original_fields(self, hf_inputs, hf_processor_mm_kwargs)
        result["image_embeds"] = MultiModalFieldConfig.batched("image")
        return result

    # audit: purpose=patch.transform; effects=unknown; role=internal
    def updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        images = mm_items.get("image")
        if images is None or images.get_count() == 0:
            return []
        tokenizer = self.info.get_tokenizer()
        marker = tokenizer.convert_tokens_to_ids(processing.IMAGE_PLACEHOLDER)
        pad = tokenizer.convert_tokens_to_ids("<|unused_200054|>")
        if marker is None or pad is None:
            raise ValueError("Inkling image special tokens are missing from the tokenizer")

        # audit: purpose=patch.transform; effects=unknown; role=internal
        def replacement(index):
            if isinstance(images, ImageEmbeddingItems):
                count = images.get_feature_size(index)
            else:
                item = out_mm_kwargs["image"][index]
                count = int(item["vision_grid_thw"].data.prod())
            return PromptUpdateDetails.select_token_id(
                [marker] + [pad] * count, pad,
            )

        return [PromptReplacement(modality="image", target=[marker],
                                  replacement=replacement)]

    # audit: purpose=patch.transform; effects=unknown; role=internal
    def embed(self, **kwargs):
        images = kwargs.get("image_embeds")
        if images is None:
            return original_embed(self, **kwargs)
        if isinstance(images, torch.Tensor) and images.ndim == 2:
            return (images,)
        return tuple(images)

    cls._get_mm_fields_config = fields
    cls.get_dummy_inputs = dummy
    cls._get_prompt_updates = updates
    Inkling2ForConditionalGeneration.embed_multimodal = embed
    cls._im_cpu_vision = True
