# every Triton kernel built for the card in this process: bf16 products that Triton cuts off (seen in its LLVM IR) and what is left in the machine code after the repair
import os, re, unsloth
from triton.backends import backends
B = backends["amd"].compiler; make = B.make_amdgcn; assert getattr(make, "_unsloth_dual_issue", False)
F = open(os.environ["DOT_OUT"] + f"/dot_{os.getpid()}.txt", "a", buffering = 1)
def spy(src, metadata, options, *a, **k):
    asm = make(src, metadata, options, *a, **k); n = (re.findall(r"define amdgpu_kernel void @(\w+)", src) or ["?"])[0]
    file = (re.findall(r'!DIFile\(filename: "([^"]+)"', src) or ["?"])[0]
    F.write(f"{file}:{n} {len(re.findall(r'= .*call .*llvm.amdgcn.fdot2.bf16.bf16', src))} {len(re.findall(r'^\s*v_dot2_bf16_bf16', asm, re.M))}\n"); return asm
spy._unsloth_dual_issue = True; B.make_amdgcn = staticmethod(spy)
