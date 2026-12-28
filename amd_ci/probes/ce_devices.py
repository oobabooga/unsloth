import argparse, contextlib, json, sys, traceback, os, time, statistics, hashlib, gc
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

p=argparse.ArgumentParser()
p.add_argument("--state")
p.add_argument("--checkout",type=Path)
p.add_argument("--out",type=Path)
args=p.parse_args()
sys.path.insert(0,str(args.checkout))
o={"state":args.state,"real":[],"mixed":[]}
try:
    for key in ["TORCHINDUCTOR_CACHE_DIR","TRITON_CACHE_DIR","UNSLOTH_COMPILE_LOCATION"]:
        os.environ[key]=str(args.checkout.parent.parent/(key+"_"+args.state+"_"+str(os.getpid())))
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"]="1"
    import unsloth
    import torch, triton
    from unsloth.kernels import utils as u, cross_entropy_loss as ce
    assert Path(ce.__file__).resolve().is_relative_to(args.checkout.resolve())
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    torch.manual_seed(3407)
    def cold_start():
        x=torch.randn(1,128,128256,device="cuda",dtype=torch.bfloat16,requires_grad=True)
        y=torch.randint(0,128256,(1,128),device="cuda")
        y[:,::5]=-100
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        f=torch.compile(ce.fast_cross_entropy_loss)
        z=f(x,y)
        z.backward()
        torch.cuda.synchronize()
        first=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated()
        gh=hashlib.sha256(x.grad.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
        torch.cuda.synchronize()
        t=time.perf_counter()
        for _ in range(100):
            x.grad=None
            f(x,y).backward()
        torch.cuda.synchronize()
        return dict(first=first,us=(time.perf_counter()-t)*1e4,peak=peak,loss=float(z.detach()),grad_hash=gh,
            breaks=sum(torch._dynamo.utils.counters["graph_break"].values()),graphs=torch._dynamo.utils.counters["stats"]["unique_graphs"])
    o["first"]=cold_start()
    torch._dynamo.reset()
    gc.collect()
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
    import os
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"]="1"
    o["train"]=[]
    for n in (40000,65537):
        for mode in ("eager","compiled","fullgraph"):
            torch._dynamo.reset()
            torch._dynamo.utils.counters.clear()
            torch.manual_seed(3407)
            w=torch.randn(8,n,device="cuda")*0.01
            x=torch.randn(8,8,device="cuda")
            a=torch.randn(8,4,device="cuda",requires_grad=True)
            b=torch.zeros(4,n,device="cuda",requires_grad=True)
            y=torch.randint(0,n,(1,8),device="cuda")
            y[0,2]=-100
            record=dict(n=n,mode=mode,losses=[],norms=[])
            o["train"].append(record)
            try:
                f=ce.fast_cross_entropy_loss
                if mode!="eager":
                    f=torch.compile(f,fullgraph=mode=="fullgraph")
                for _ in range(5):
                    out=(x@(w+a@b)).view(1,8,n).bfloat16()
                    loss=f(out,y)
                    loss.backward()
                    record["losses"].append(float(loss.detach()))
                    record["norms"].append(float(b.grad.norm()))
                    with torch.no_grad():
                        a.sub_(a.grad,alpha=0.01)
                        b.sub_(b.grad,alpha=0.01)
                        a.grad=b.grad=None
                record["delta"]=float(b.detach().norm())
            except Exception:
                record["error"]=traceback.format_exc()[-1500:]
            record["breaks"]=sum(torch._dynamo.utils.counters["graph_break"].values())
            record["graphs"]=torch._dynamo.utils.counters["stats"]["unique_graphs"]
    o["timings"]=[]
    o["free"]=torch.cuda.mem_get_info()[0]
    for n in (40000,128256):
        for mode in ("eager","compiled","dynamic_fullgraph"):
            torch._dynamo.reset()
            torch._dynamo.utils.counters.clear()
            torch.manual_seed(3407)
            x=torch.randn(1,128,n,device="cuda",dtype=torch.bfloat16,requires_grad=True)
            y=torch.randint(0,n,(1,128),device="cuda")
            y[:,::5]=-100
            row={"v":n,"mode":mode}
            o["timings"].append(row)
            try:
                fn=ce.fast_cross_entropy_loss
                if mode=="compiled":fn=torch.compile(fn)
                if mode=="dynamic_fullgraph":fn=torch.compile(fn,fullgraph=True,dynamic=True)
                def step():
                    x.grad=None
                    z=fn(x,y)
                    z.backward()
                    return z.detach()
                torch.cuda.synchronize()
                t=time.perf_counter()
                loss=step()
                torch.cuda.synchronize()
                row.update(cold=time.perf_counter()-t,loss=float(loss),norm=float(x.grad.float().norm()))
                row["grad_hash"]=hashlib.sha256(x.grad.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                oracle=x.detach().double().requires_grad_()
                ref=torch.nn.functional.cross_entropy(oracle.reshape(-1,n),y.flatten())
                ref.backward()
                row["fp64"]=float(ref.detach())
                row["rel_grad"]=float((x.grad.double()-oracle.grad).norm()/oracle.grad.norm())
                del oracle,ref
                for _ in range(15):step()
                torch.cuda.synchronize()
                gc.collect()
                x.grad=None
                row["alloc"]=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                samples=[]
                for _ in range(11):
                    torch.cuda.synchronize()
                    t=time.perf_counter()
                    for i in range(40):step()
                    torch.cuda.synchronize()
                    samples.append(round((time.perf_counter()-t)*25000,2))
                row.update(us=statistics.median(samples),samples=samples,peak=torch.cuda.max_memory_allocated())
                row["increment"]=row["peak"]-row["alloc"]
                if mode=="dynamic_fullgraph":
                    for length in (63,129,128):
                        x=torch.randn(1,length,n,device="cuda",dtype=torch.bfloat16,requires_grad=True)
                        y=torch.randint(0,n,(1,length),device="cuda")
                        z=step()
                        g=x.grad
                        x.grad=None
                        ref=ce.fast_cross_entropy_loss(x,y)
                        ref.backward()
                        torch.testing.assert_close(z,ref.detach(),rtol=1e-5,atol=1e-5)
                        torch.testing.assert_close(g,x.grad,rtol=2e-2,atol=2e-3)
                        del g,ref,z
            except Exception:
                row["error"]=traceback.format_exc()[-1600:]
            row["breaks"]=sum(torch._dynamo.utils.counters["graph_break"].values())
            row["graphs"]=torch._dynamo.utils.counters["stats"]["unique_graphs"]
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
args.out.write_text(json.dumps(o,indent=2),encoding="utf-8")
print(o)
