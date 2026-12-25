import torch, torch.nn.functional as F, torch.utils.checkpoint as tc
import unsloth
from unsloth.utils import attention_dispatch as ad
print(ad.__file__, ad._torch_checkpoint)
ad._ROCM_MATH_SCORES_BUDGET=4*12*4*3
n=[0]
def sdpa(*a,**k): n[0]+=1; return F.scaled_dot_product_attention(*a,**k)
def f(x):
    x = x*w
    o=ad._rocm_chunked_math_sdpa(sdpa,(x,x,x),{"is_causal":True}); return (o*o).sum(-1)
w=torch.randn(8,requires_grad=True); x0=torch.randn(1,4,12,8,requires_grad=True)
from unsloth_zoo.gradient_checkpointing import UnslothCheckpointFunction, unsloth_checkpoint
def run(name,g):
    n[0]=0; w.grad=None
    y=g(x0); a=n[0]; y.sum().backward(); print(name,"fwd",a,"bwd",n[0]-a, "grad",float(w.grad.abs().sum()))
run("plain",f); run("nonre",lambda x: tc.checkpoint(f,x,use_reentrant=False)); run("re",lambda x: tc.checkpoint(f,x,use_reentrant=True))
try: run("unsloth",lambda x: unsloth_checkpoint(f,x,use_reentrant=True))
except Exception as e: print("unsloth",repr(e)[:300])
