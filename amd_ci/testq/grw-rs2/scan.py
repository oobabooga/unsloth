"""scan.py DIR UNSLOTHFILE: unsafe pairs in every machine code below DIR"""
import os, runpy, sys
split = runpy.run_path(sys.argv[2])["split_unsafe_pairs"]
n = bad = pairs = 0; names = {}
for r, _, fs in os.walk(sys.argv[1]):
    for f in fs:
        if f.endswith(".amdgcn"):
            _, a, b = split(open(os.path.join(r, f)).read()); n += 1; bad += a + b > 0; pairs += a + b
            if a + b: names[f[:-7]] = a + b
print("CODE", sys.argv[1].split("/")[-1], "kernels", n, "with unsafe pairs", bad, "pairs", pairs, names, flush = True)
