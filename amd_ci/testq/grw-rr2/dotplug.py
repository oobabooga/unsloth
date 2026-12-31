# every Triton kernel built in this process: how many bf16 products it cuts off (v_dot2_bf16_bf16)
import atexit, collections, os, unsloth, re
from triton.backends import backends
B, C = backends["amd"].compiler, collections.OrderedDict(); make = B.make_amdgcn
def spy(src, metadata, options, *a, **k):
    asm = make(src, metadata, options, *a, **k); n = (re.findall(r"define amdgpu_kernel void @(\w+)", src) or ["?"])[0]; c = C.setdefault(n, [0, 0, 0]); c[0] += 1; d = len(re.findall(r"^\s*v_dot2_bf16_bf16", asm, re.M)); c[1] += d > 0; c[2] = max(c[2], d); return asm
B.make_amdgcn = staticmethod(spy)
def end():
    with open(os.environ["DOT_OUT"] + f"/dot_{os.getpid()}.txt", "w") as f:
        for n, (b, w, m) in C.items(): f.write(f"{n} {b} {w} {m}\n")
atexit.register(end)
