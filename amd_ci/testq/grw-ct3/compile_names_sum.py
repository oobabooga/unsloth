# compile_names_sum.py LOG : what was compiled more than once, seconds, and what differed
import collections, json, re, sys
R = collections.defaultdict(list); STEP_ = ["before"]; BY = collections.defaultdict(lambda: [0, 0.0]); why = collections.Counter(); L = open(sys.argv[1], errors = "replace").read().split("\n")
for l in L:
    m = re.search(r"NM S step (\d+)", l)
    if m: STEP_[0] = f"step {m[1]}"
    m = re.search(r"NM ([FGTN]) ([\d.]+) (.*)", l)
    if m: R[m[1]].append((float(m[2]), m[3])); b = BY[(STEP_[0], m[1])]; b[0] += 1; b[1] += float(m[2])
    if m and m[1] == "F" and STEP_[0] not in ("before", "step 1"): print("LATE", STEP_[0], m[2], m[3][:260])
    m = re.search(r"- \d+/\d+: (.*)", l)
    if m: why[re.sub(r"\d{5,}", "N", m[1])[:170]] += 1
for k, name in (("F", "Dynamo frames"), ("G", "Inductor graphs (inside the frames)"), ("T", "Triton kernels"), ("N", "NVRTC programs")): print(f"{name}: {len(R[k])}, {sum(s for s, _ in R[k]):.1f} s")
G = collections.defaultdict(list)
for s, t in R["F"]: a, _, b = t.partition(" | "); w = a.split(); G[(*w[:3], "/".join(w[-1].split("/")[:3]))].append((s, b))
print("BY STEP", {f"{a} {b}": [c, round(d, 1)] for (a, b), (c, d) in BY.items()})
print("\nFRAMES compiled more than once: times, seconds, frame, grad, layer")
for k, v in sorted(G.items(), key = lambda x: -sum(s for s, _ in x[1])):
    if len(v) > 1:
        print(f"{len(v):3} {sum(s for s, _ in v):6.1f}", *k); d = [dict(x.split("=", 1) for x in b.split() if "=" in x) for _, b in v]
        for n in sorted(set().union(*d)):
            q = [x.get(n, "-") for x in d]
            if len(set(q)) > 1: print("         differs:", n, " | ".join(q)[:260])
print("\nREASONS PyTorch gives"); [print(f"{n:4}", w) for w, n in why.most_common(25)]
K = collections.defaultdict(list); IND = r"triton_(poi|red|per)_fused"
for s, t in R["T"]: n, kept, j = t.split(" ", 2); K[n].append((s, kept, json.loads(j)))
fused = [x for n, v in K.items() if re.match(IND, n) for x in v]; print(f"\nTRITON made by Inductor: {len(fused)}, {sum(x[0] for x in fused):.1f} s")
print("OURS built more than once: variants, seconds, kernel, what differs")
for n, v in sorted(K.items(), key = lambda x: -sum(y[0] for y in x[1])):
    if len(v) < 2 or re.match(IND, n): continue
    df = {}
    for part in ("sig", "con", "opt"):
        ds = [x[2][part] if isinstance(x[2][part], dict) else {part: x[2][part]} for x in v]
        for a in set().union(*ds):
            q = sorted({str(x.get(a, "-")) for x in ds})
            if len(q) > 1: df[a] = q
    print(f"{len(v):3} {sum(x[0] for x in v):6.1f} {n} ({sum(x[1] == 'built' for x in v)} built)", {a: q[:6] for a, q in df.items()} or "SAME arguments")
if "--graphs" in sys.argv:
    import difflib, glob, os
    A, B = ({os.path.basename(f)[4:14]: open(f).read() for f in sorted(glob.glob(d + "/*.txt"))} for d in sys.argv[sys.argv.index("--graphs") + 1:][:2])
    code = lambda t: t.split("\nINPUTS\n")[0]; new = [k for k in B if k not in A]; print(f"\nGRAPHS first process {len(A)}, second {len(B)}, of these with a key of the first {len(B) - len(new)}, new {len(new)}")
    for k in new:
        same = [a for a in A if code(A[a]) == code(B[k])]; pick = same[0] if same else max(A, key = lambda a: difflib.SequenceMatcher(None, code(A[a])[:6000], code(B[k])[:6000]).quick_ratio(), default = None)
        print(f"{k} nodes {code(B[k]).count(chr(10))}:", "SAME CODE as" if same else "nearest", pick)
        if pick: print("\n".join("     " + x[:230] for x in list(difflib.unified_diff(A[pick].split("\n"), B[k].split("\n"), lineterm = "", n = 0))[2:22] if not x.startswith("@@")))
