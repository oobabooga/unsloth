import argparse, contextlib, json, sys, traceback
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

p=argparse.ArgumentParser()
p.add_argument("--state")
p.add_argument("--checkout",type=Path)
p.add_argument("--out",type=Path)
a=p.parse_args()
sys.path.insert(0,str(a.checkout))
o={"state":a.state,"real":[],"mixed":[]}
try:
    import unsloth
    import torch, triton
    from unsloth.kernels import utils as u, cross_entropy_loss as ce
    assert Path(ce.__file__).resolve().is_relative_to(a.checkout.resolve())
    o.update(hip=torch.version.hip,torch=torch.__version__,triton=triton.__version__,
             arch=torch.cuda.get_device_properties(0).gcnArchName,cap=u.max_num_warps())
    class Spy:
        def __init__(self,k):
            self.k=k
        def __getitem__(self,grid):
            def run(*args,**kw):
                launches.append(kw["num_warps"])
                return self.k[grid](*args,**kw)
            return run
    for n in (4096,40000,65537,128256,262144):
        for dtype in (torch.float16,torch.bfloat16):
            g=torch.Generator(device="cuda").manual_seed(n)
            x=torch.randn(1,16,n,generator=g,device="cuda").to(dtype).requires_grad_()
            y=torch.randint(0,n,(1,16),device="cuda",generator=g)
            y[:,::5]=-100
            y[0,1:3]=torch.tensor([0,n-1],device="cuda")
            z=x.detach().double().requires_grad_()
            expected=torch.nn.functional.cross_entropy(z.flatten(0,1),y.flatten())
            expected.backward()
            launches=[]
            name="_cross_entropy_forward" if n<=65536 else "_chunked_cross_entropy_forward"
            with patch.object(ce,name,Spy(getattr(ce,name))):
                loss=ce.fast_cross_entropy_loss(x,y)
                loss.backward()
            o["real"].append(dict(n=n,dtype=str(dtype),warps=launches,
                loss=float(loss.detach()),norm=float(x.grad.float().norm()),
                loss_error=float((loss.detach().double()-expected.detach()).abs()),
                grad_error=float((x.grad.double()-z.grad).norm()/z.grad.norm())))
    current=0
    @contextlib.contextmanager
    def device(index):
        global current
        prev,current=current,index
        try:
            yield
        finally:
            current=prev
    def target():
        return NS(arch=("gfx1151","gfx942")[current],warp_size=(32,64)[current])
    fake=NS(runtime=NS(driver=NS(active=NS(get_current_target=target))))
    with patch.object(u,"triton",fake),patch.object(torch.cuda,"device",device),patch.object(torch.cuda,"current_device",lambda:current):
        for order in [(0,1),(1,0)]:
            u.max_num_warps.cache_clear()
            u.is_cdna.cache_clear()
            ce._chunked_forward_config_at.cache_clear()
            for i in order:
                w=ce._chunked_forward_config(torch.device("cuda",i),128256)[1]
                with device(i):
                    cdna=u.is_cdna()
                    implicit=u.max_num_warps()
                o["mixed"].append([i,w,implicit,cdna,current])
except Exception:
    o["error"]=traceback.format_exc()
    print(o["error"])
a.out.write_text(json.dumps(o,indent=2),encoding="utf-8")
print(o)
