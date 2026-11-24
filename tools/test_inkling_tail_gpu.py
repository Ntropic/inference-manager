from pathlib import Path
import torch
from inference_manager.monkey_patches import load_module
from vllm.models.inkling2.nvidia.ops import sconv
root=Path('/home/vllm/inference-manager/.inference-manager/monkey_patches')
p=load_module(root/'inkling/sconv_tail/patch_sconv_tail.py',root)
torch.manual_seed(42)
d='cuda'; x=torch.randn(16,32,device=d,dtype=torch.bfloat16); weight=torch.randn(32,4,device=d,dtype=torch.bfloat16)
cache=torch.zeros((3,1,8,32),device=d,dtype=torch.bfloat16)
positions=torch.arange(16,device=d); seq=torch.zeros(16,device=d,dtype=torch.int32); slots=torch.arange(16,device=d); table=torch.tensor([[0,1]],device=d,dtype=torch.int32); starts=torch.zeros(16,device=d,dtype=torch.int32)
p.apply()
cache2=torch.zeros_like(cache)
result=sconv.short_conv(x,weight,cache2,positions,table,seq,slots,starts,0,32)
torch.cuda.synchronize()
ref=torch.zeros_like(result, dtype=torch.float32)
for t in range(16):
 for k in range(4):
  if t-3+k>=0: ref[t] += weight[:,k].float()*x[t-3+k].float()
 ref[t] = (ref[t] + x[t].float()) * (5 ** -0.5)
torch.testing.assert_close(result,ref.to(torch.bfloat16),rtol=0,atol=0)
assert torch.count_nonzero(cache2[0]).item()==0
assert torch.equal(x[8:16],cache2[1,0])
print('GPU: output matches reference; null block stays untouched; backed tail matches')
