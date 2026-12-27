"""b60cmp.py DIR: every run against the float32 reference"""
import glob, json, sys, torch, statistics as st
import os, subprocess
d = sys.argv[1]; H = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(d + "/b60_ref_4bit.pt") and os.path.exists(H + "/plan.txt"):
    e = dict(os.environ); e.pop("PYTHONPATH")
    for name, cmd, env in (("plainlin2", [H + "/plainlin.py", d], e), ("reallm", [H + "/reallm.py"], e), ("gm_cost_1p", [H + "/gmcost.py"], dict(e, CASES = "((8, 256), (32, 64))", PYTHONPATH = H + "/trees/core:" + H + "/trees/1p")), ("e2b_4bit_all", [H + "/e2b.py", d + "/e2b_4bit_all.json", "4bit"], dict(os.environ, NF4ALL = "1", SHAPES = "1x512,1x2048", FAST = "1", EXP = "all", UNSLOTH_COMPILE_LOCATION = H + "/cc_eall")), ("b60_ref_4bit", [H + "/b60.py", d + "/b60_ref_4bit.json", "ref", "4bit"], dict(os.environ, UNSLOTH_COMPILE_LOCATION = H + "/cc_ref"))):
        print("==", name, subprocess.run([sys.executable, "-u", *cmd], env = env, stdout = open(f"{d}/{name}.log", "w"), stderr = subprocess.STDOUT).returncode, flush = True)
R = {f.split("/")[-1][4:-5]: json.load(open(f)) for f in sorted(glob.glob(d + "/b60_*4bit.json"))}; W = {k: torch.load(f"{d}/b60_{k}.pt") for k in R if R[k].get("loss")}; ref = next(k for k in W if "ref" in k); r = W[ref]
def flat(w): return torch.cat([(w["A"][n] - w["start"][n]).flatten() for n in w["A"]]), torch.cat([w["B"][n].flatten() for n in w["B"]])
ra, rb = flat(r)
for k in W:
    a, b = flat(W[k]); l, q = R[k]["loss"], R[ref]["loss"]; c = lambda x, y: float(torch.nn.functional.cosine_similarity(x.double(), y.double(), 0))
    print("CMP", k, "mean |loss - ref|", round(st.mean(abs(x - y) for x, y in zip(l, q)), 5), "mean loss", round(st.mean(l), 5), "last 20", round(st.mean(l[-20:]), 5), "ref", round(st.mean(q[-20:]), 5), "LoRA A update cos", round(c(a, ra), 4), "B cos", round(c(b, rb), 4), "distance", round(float((b - rb).norm() / rb.norm()), 4))
