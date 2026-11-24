from pathlib import Path
from inference_manager.monkey_patches import load_module
import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
root=Path('.inference-manager/monkey_patches').resolve()
p=load_module(root/'inkling/sconv_tail/patch_sconv_tail.py',root)
layer=p.InklingSconvTailManager.layer_config(AttentionSpec(block_size=8,num_kv_heads=1,head_size=1,dtype=torch.float32),sliding_window=4,max_in_flight_steps=2)
for n in (512,4096,32768): assert p.InklingSconvTailManager.max_admission_blocks(layer.manager_config,8,n,1<<20)==9
manager=layer.manager_cls(KVCacheGroup.from_layers({'layer':layer}),block_pool=BlockPool(num_gpu_blocks=256,enable_caching=True,hash_block_size=8),enable_caching=True,kv_cache_group_id=0,scheduler_block_size=64,needs_kv_cache_zeroing=False,max_admission_blocks_per_request=9,retention_interval=0)
backed=set()
for start in range(0,1000,256):
 end=min(start+256,1000)
 manager.remove_skipped_blocks('r',max(start-256,0),num_prompt_tokens=1000)
 count=manager.get_num_blocks_to_allocate('r',end,[],start,start,end)
 first=len(manager.req_to_blocks['r']);new=manager.allocate_new_blocks('r',end,end)
 assert count == sum(not b.is_null for b in new)
 backed |= {first+i for i,b in enumerate(new) if not b.is_null}
assert backed=={31,63,95,119,124},backed
p.apply()
assert not torch.cuda.is_initialized()
print('PR69181 admission and prefix-boundary allocation checks passed; patch applied without CUDA')
