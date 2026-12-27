"""b60cmp.py DIR: every run against the float32 reference"""
import glob, json, sys, torch, statistics as st
d = sys.argv[1]; R = {f.split("/")[-1][4:-5]: json.load(open(f)) for f in sorted(glob.glob(d + "/b60_*4bit.json"))}; W = {k: torch.load(f"{d}/b60_{k}.pt") for k in R if R[k].get("loss")}; ref = next(k for k in W if "ref" in k); r = W[ref]
def flat(w): return torch.cat([(w["A"][n] - w["start"][n]).flatten() for n in w["A"]]), torch.cat([w["B"][n].flatten() for n in w["B"]])
ra, rb = flat(r)
for k in W:
    a, b = flat(W[k]); l, q = R[k]["loss"], R[ref]["loss"]; c = lambda x, y: float(torch.nn.functional.cosine_similarity(x.double(), y.double(), 0))
    print("CMP", k, "mean |loss - ref|", round(st.mean(abs(x - y) for x, y in zip(l, q)), 5), "mean loss", round(st.mean(l), 5), "last 20", round(st.mean(l[-20:]), 5), "ref", round(st.mean(q[-20:]), 5), "LoRA A update cos", round(c(a, ra), 4), "B cos", round(c(b, rb), 4), "distance", round(float((b - rb).norm() / rb.norm()), 4))
