# loadcheck.py : at exit, how many Triton kernels this process loaded, and how many of them still hold an unsafe pair; and the same for the machine code that Inductor's C++ wrappers name
import atexit, glob, os, re, unsloth
from unsloth import _triton_dual_issue as D
from triton.compiler import compiler as C
real, N = C.CompiledKernel._init_handles, {}
def init(self):
    if self.module is None: N[self.hash] = sum(D.split_unsafe_pairs(self.asm["amdgcn"])[1:])
    return real(self)
C.CompiledKernel._init_handles = init
def show():
    libs = {l.split()[-1] for l in open("/proc/self/maps") if l.rstrip().endswith(".so") and ("inductor" in l or "/c_" in l)}; named = set()
    for l in libs:
        for x in re.findall(rb"[\w/.\-+]+\.hsaco", open(l, "rb").read()): named.add(x.decode())
    bad = 0
    for h in named:
        a = h[:-6] + ".amdgcn"; bad += os.path.exists(a) and sum(D.split_unsafe_pairs(open(a).read())[1:]) > 0
    print("LOADED", os.environ.get("TAG"), "kernels", len(N), "with unsafe pairs", sum(v > 0 for v in N.values()), "| C++ wrappers", len(libs), "naming", len(named), "with unsafe pairs", int(bad), flush = True)
atexit.register(show)
