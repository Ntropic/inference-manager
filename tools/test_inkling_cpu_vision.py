from pathlib import Path
from inference_manager.monkey_patches import load_module, patch_overrides
import torch
from transformers.feature_extraction_utils import BatchFeature
from vllm.models.inkling2 import processing
from vllm.multimodal.parse import ImageEmbeddingItems, MultiModalDataItems
root=Path('.inference-manager/monkey_patches').resolve()
p=load_module(root/'inkling/cpu_vision/patch_cpu_vision.py',root)
assert patch_overrides(root/'inkling/cpu_vision/patch_cpu_vision.py') == {'transformers':'==5.23.0'}
p.apply(); p.apply()
from vllm.renderers import inkling_encoding
assert list(inkling_encoding._iter_inkling2_parts([{"type": "image_embeds"}])) == [("image", "")]
a=torch.randn(3,2304); b=torch.randn(5,2304)
fields=processing.Inkling2MultiModalProcessor._get_mm_fields_config(None, BatchFeature({'image_embeds':[a,b]}), {})
assert 'image_embeds' in fields
from vllm.multimodal.inputs import MultiModalKwargsItems
items=MultiModalKwargsItems.from_hf_inputs(BatchFeature({'image_embeds':[a,b]}),fields)
assert len(items['image'])==2
from vllm.renderers.chat_utils.item_tracker import _get_embeds_data
from types import SimpleNamespace
ctx=SimpleNamespace(model_config=SimpleNamespace(get_inputs_embeds_size=lambda:2304))
proc=SimpleNamespace(info=SimpleNamespace(ctx=ctx),_get_mm_fields_config=lambda data,opts:processing.Inkling2MultiModalProcessor._get_mm_fields_config(None,data,opts))
merged=_get_embeds_data('image',[a,b],proc)
parsed=processing.Inkling2MultiModalDataParser(expected_hidden_size=2304)._parse_image_data(merged)
assert isinstance(parsed,ImageEmbeddingItems) and parsed.get_count()==2
mm=MultiModalDataItems({'image':parsed})
from types import SimpleNamespace
from transformers import AutoTokenizer
tokenizer=AutoTokenizer.from_pretrained('/models/pruned/Inkling-2-Mini-latin-all',local_files_only=True)
fake=SimpleNamespace(info=SimpleNamespace(get_tokenizer=lambda: tokenizer))
updates=processing.Inkling2MultiModalProcessor._get_prompt_updates(fake,mm,{},items)
assert updates[0].target == [121844]
assert updates[0].replacement(0).full == [121844]+[121893]*3
assert len(updates)==1
from vllm.models.inkling2.nvidia.model import Inkling2ForConditionalGeneration
outputs=Inkling2ForConditionalGeneration.embed_multimodal(None,image_embeds=[a,b])
assert outputs[0].shape==(3,2304) and outputs[1].shape==(5,2304)
print('image embeddings parsed, grouped, and passed to model')
