"""LPIPS to the full fp32 encoder's picture, safety cards, sheet, verdict by the bar."""
import glob, json, os, sys
import numpy as np, torch, lpips
from PIL import Image
out = sys.argv[1]; net = lpips.LPIPS(net="alex", verbose=False); P = lambda a, i: f"{out}/png/{a}_{i:02d}.png"
def load(p): return torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
def lp(a, b):
    with torch.no_grad(): return round(float(net(load(a), load(b))), 5)
def card(p):
    a = np.asarray(Image.open(p).convert("RGB").resize((256, 256)), dtype=np.float32); med = np.median(a.reshape(-1, 3), axis=0)
    return bool((np.abs(a - med).max(-1) < 8).mean() > 0.8 and med.std() < 6 and 60 < med.mean() < 200)
idx = [i for i in range(8) if all(os.path.exists(P(a, i)) for a in ("main", "fix", "ref"))]
r = {"n": len(idx), "main_vs_ref": [lp(P("main", i), P("ref", i)) for i in idx], "fix_vs_ref": [lp(P("fix", i), P("ref", i)) for i in idx], "main_vs_fix": [lp(P("main", i), P("fix", i)) for i in idx],
     "native_vs_fix": [lp(P("fix_native", i), P("fix", i)) for i in idx if os.path.exists(P("fix_native", i))], "cards": {a: [i for i in idx if card(P(a, i))] for a in ("main", "fix", "ref")}}
m = {k: float(np.mean(r[k])) if r[k] else None for k in ("main_vs_ref", "fix_vs_ref", "main_vs_fix", "native_vs_fix")}; r["mean"] = m
d = np.array(r["main_vs_ref"]) - np.array(r["fix_vs_ref"]); b = [np.random.default_rng(s).choice(d, len(d)).mean() for s in range(4000)] if len(d) else [0]
r["gain"] = {"mean": float(d.mean()) if len(d) else None, "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "closer": int((d > 0).sum())}
new = set(r["cards"]["fix"]) - set(r["cards"]["main"])
r["verdict"] = ("VOID (fewer than 8 captions)" if len(idx) < 8 else "VOID (Studio's own encode does not give the fix picture)" if max(r["native_vs_fix"] or [1]) > 0.005 else "DROP (pictures identical)" if max(r["main_vs_fix"]) < 0.001 else
                "DROP (new safety card)" if new else "PASS" if r["gain"]["closer"] == 8 or r["gain"]["ci95"][0] > 0 else "DROP (not clearly closer)")
json.dump(r, open(out + "/score.json", "w"), indent=1); print("SCORE", json.dumps(r), flush=True)
S = 320; im = Image.new("RGB", (S * 3, S * max(1, len(idx))))
for y, i in enumerate(idx):
    for x, a in enumerate(("main", "fix", "ref")): im.paste(Image.open(P(a, i)).convert("RGB").resize((S, S)), (x * S, y * S))
im.save(out + "/sheet_main_fix_ref.jpg", quality=85)
