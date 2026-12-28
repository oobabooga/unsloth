"""Where the seconds of a LoRA change go: 1,660 wrapped layers with the shapes of a published LoRA, base weights of one shared value. swapbench.py BACKEND DEVICE FOLDER"""
import cProfile, json, os, pstats, struct, sys, time, types
B, D, W = sys.argv[1], sys.argv[2], sys.argv[3]; sys.path.insert(0, B); os.chdir(B); import torch
from safetensors.torch import save_file
from core.inference import video_lora as v, video_gguf_lora as g, video_lora_swap as s
torch.set_grad_enabled(False); os.makedirs(W, exist_ok = True); N = int(os.environ.get("BLOCKS", "48"))
SH = {**{f"attn{i}.{q}": (4096, 4096) for i in (1, 2) for q in ("to_q", "to_k", "to_v", "to_out.0")}, "ff.net.0.proj": (4096, 16384), "ff.net.2": (16384, 4096), **{f"audio_{q}": (2048, 2048) for q in "abcdefghijklmnopqrstuvwx"}}
class Net(torch.nn.Module): pass
def net(dev):
    m = Net(); m.transformer_blocks = torch.nn.ModuleList()
    for _ in range(N):
        b = torch.nn.Module(); m.transformer_blocks.append(b)
        for n, (i, o) in SH.items():
            *path, leaf = n.split("."); p = b
            for q in path:
                if q not in p._modules: p.add_module(q, torch.nn.Module())
                p = p._modules[q]
            l = torch.nn.Linear(1, 1, bias = False); l.in_features, l.out_features = i, o; l.weight = torch.nn.Parameter(torch.zeros(1, dtype = torch.bfloat16, device = dev).expand(o, i), requires_grad = False); p.add_module(leaf, l)
    return m
def file(name, rank, only = None, dtype = torch.bfloat16):
    p = f"{W}/{name}.safetensors"
    if not os.path.exists(p):
        st = {}
        for k in range(N):
            for n, (i, o) in SH.items():
                if only and only not in n: continue
                st[f"transformer_blocks.{k}.{n}.lora_A.weight"] = torch.full((rank, i), .01, dtype = dtype); st[f"transformer_blocks.{k}.{n}.lora_B.weight"] = torch.full((o, rank), .01, dtype = dtype)
        save_file(st, p); print("file", name, len(st), round(os.path.getsize(p) / 1e9, 2), "GB", flush = True)
    return p
a, b, c = file("a", 32), file("b", 32, "attn", torch.float32), file("c", 48); v._not_ltx2_module = lambda k: None; v.ltx2_module_name = lambda m: m
sync = lambda: torch.cuda.synchronize() if D == "cuda" else None
m = net(D); t = time.time(); d = v.read_deltas([(a, 1.0)], family = "ltx-2.5", as_stored = True); t1 = time.time(); g.attach_(m, d); sync(); print(f"attach: read {t1 - t:.2f} s, attach {time.time() - t1:.2f} s", flush = True)
for name, files in (("b", [(b, 1.0)]), ("a", [(a, 1.0)]), ("a+b", [(a, 1.0), (b, .8)]), ("c", [(c, 1.0)]), ("a", [(a, 1.0)]), ("a again, same size", [(a, .5)])):
    p = cProfile.Profile(); t = time.time(); w = s.prepare(m, files, family = "ltx-2.5", component = "transformer"); t1 = time.time(); p.enable(); w(); sync(); p.disable(); t2 = time.time(); print(f"to {name}: prepare {t1 - t:.2f} s, write {t2 - t1:.2f} s", flush = True)
    if name in ("b", "c"): pstats.Stats(p).sort_stats("tottime").print_stats(9)
if D == "cuda":
    x = [torch.full((4096, 32), .1, dtype = torch.bfloat16) for _ in range(3000)]
    for n, f in (("one by one", lambda: [q.to(D) for q in x]), ("pinned one by one", lambda: [q.pin_memory().to(D) for q in x]), ("in one", lambda: torch.cat([q.flatten() for q in x]).to(D)), ("copy_ into", None)):
        if f is None: y = [torch.empty(4096, 32, dtype = torch.bfloat16, device = D) for _ in x]; f = lambda: [q.copy_(r) for q, r in zip(y, x)]
        t = time.time(); z = f(); sync(); print(f"3000 tensors, {n}: {time.time() - t:.2f} s", flush = True)
