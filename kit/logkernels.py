"""stdin: AMD_LOG_LEVEL output of one program. Prints which kernels started with scratch memory and how often. Reads line by line, keeps nothing."""
import collections, re, shutil, subprocess, sys
A = collections.Counter(); B = collections.Counter(); name, n, C, total, sizes = "?", 0, collections.Counter(), 0, collections.Counter(); last = 0; up = 0
for l in sys.stdin.buffer:
    l = l.decode(errors="replace")
    if "ShaderName" in l:
        m = re.search(r"ShaderName\s*:\s*(\S+)", l); name = m[1] if m else "?"
    elif "Dispatch Header" in l:
        m = re.search(r"private_seg_size=(\d+)", l); total += 1; A[name] += 1; s = int(m[1]) if m else -1
        if s > 0: C[(s, name)] += 1
        if re.search(r"Cijk_|Contraction|rocblas|gemm", name, re.I): B[name] += 1
        if s > last: up += 1; last = s
names = sorted({k[1] for k in C}); d = dict(zip(names, names))
if shutil.which("c++filt") and names:
    out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.split("\n"); d = {a: re.sub(r"\(.*", "", b.replace("(anonymous namespace)::", "").replace("void ", "")) for a, b in zip(names, out)}
print("LAUNCHES", total, "with scratch", sum(C.values()), "kinds", len(C), "largest bytes per lane", max([k[0] for k in C] or [0]), "steps up", up)
for (s, k), c in sorted(C.items(), key=lambda x: -x[0][0])[:40]: print("  SCRATCH %5d bytes  %6d launches  %s" % (s, c, d[k][:150]))
print("BLAS launches", sum(B.values()), "kinds", len(B))
for k, c in B.most_common(25): m = re.search(r"(Cijk_\w+?_BH).*?(MT\d+x\d+x\d+)", k); print("  BLAS %6d launches  %s" % (c, " ".join(m.groups()) if m else k[:120]))
if len(sys.argv) > 1: open(sys.argv[1], "w").write("".join("%d %s\n" % (c, k) for k, c in A.most_common()))   # every kernel that started
