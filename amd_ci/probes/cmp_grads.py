"""cmp_grads.py OUT A B [C]: per-step loss difference and per-tensor LoRA gradient distance of B (and C) against A."""
import json, sys, torch
out, ref, *rest = sys.argv[1:]
A, ga = json.load(open(ref)), torch.load(ref + ".grads.pt")
res = {"ref": ref}
for p in rest:
    B, gb = json.load(open(p)), torch.load(p + ".grads.pt")
    rows = []
    for i, (x, y) in enumerate(zip(ga, gb)):
        assert x.keys() == y.keys()
        fx, fy = torch.cat([x[k].flatten() for k in x]), torch.cat([y[k].flatten() for k in x])
        worst = max(((x[k] - y[k]).norm() / x[k].norm().clamp_min(1e-12)).item() for k in x)
        rows.append({"tokens": A["tokens"][i], "same_tokens": A["tokens"][i] == B["tokens"][i], "dloss": B["loss"][i] - A["loss"][i],
                     "rel": ((fx - fy).norm() / fx.norm()).item(), "cos": torch.nn.functional.cosine_similarity(fx, fy, 0).item(), "worst_tensor": worst})
    res[p] = {"rows": rows, "max_rel": max(r["rel"] for r in rows), "min_cos": min(r["cos"] for r in rows), "max_dloss": max(abs(r["dloss"]) for r in rows)}
    print("CMP", p, {k: v for k, v in res[p].items() if k != "rows"}, flush = True)
json.dump(res, open(out, "w"), indent = 1)
