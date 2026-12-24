#!/usr/bin/env python3
"""r21n_score.py DIR TMP: distance of each INT8 attention clip to the same clip with exact attention, with a LoRA (P to M) and without (A to N): LPIPS over 16 frames, PSNR, sound log-mel L1."""
import json, subprocess, sys, urllib.request
from pathlib import Path
import numpy as np
D, T = Path(sys.argv[1]), Path(sys.argv[2]) / "lpips"; sys.path[:0] = [str(Path(__file__).resolve().parent), str(T)]
from audio_score import logmel
import av, torch
def frames(f):
    with av.open(str(f)) as c: v = [x.to_ndarray(format = "rgb24") for x in c.decode(video = 0)]
    return np.stack([v[i] for i in np.linspace(0, len(v) - 1, 16).round().astype(int)])
def audio(f):
    with av.open(str(f)) as c:
        if not c.streams.audio: return None, 0
        s = c.streams.audio[0]; return np.concatenate([x.to_ndarray() for x in c.decode(s)], -1).astype(np.float64), s.rate
net = None
try:
    T.mkdir(parents = True, exist_ok = True)
    if not (T / "lpips").exists():   # the wheel only: its code and the small linear weights; the AlexNet weights come from torchvision
        u = [x["url"] for x in json.load(urllib.request.urlopen("https://pypi.org/pypi/lpips/0.1.4/json", timeout = 60))["urls"] if x["url"].endswith(".whl")][0]; (T / "l.whl").write_bytes(urllib.request.urlopen(u, timeout = 60).read()); subprocess.run([sys.executable, "-m", "zipfile", "-e", str(T / "l.whl"), str(T)], check = True)
    import importlib; importlib.invalidate_caches()
    try: import scipy.ndimage  # noqa: F401
    except ImportError:   # only lpips' trainer wants it
        import types
        n = types.ModuleType("scipy.ndimage"); n.zoom = None; sys.modules.update({"scipy": types.ModuleType("scipy"), "scipy.ndimage": n})
    import lpips
    dev = "cuda" if torch.cuda.is_available() else "cpu"; net = lpips.LPIPS(net = "alex", verbose = False).eval().to(dev)
except Exception as e: print("LPIPS missing:", repr(e)[:300], flush = True)
t = lambda x: torch.from_numpy(x.astype(np.float32) / 127.5 - 1).permute(0, 3, 1, 2)
def dist(f, g):
    x, y = frames(f), frames(g); o = {"psnr_db": round(float(np.mean([10 * np.log10(255 ** 2 / max(1e-9, np.mean((i.astype(np.float32) - j) ** 2))) for i, j in zip(x, y)])), 2)}
    if net is not None:
        with torch.no_grad(): o["lpips"] = round(float(np.mean([float(net(t(x[i : i + 1]).to(dev), t(y[i : i + 1]).to(dev))) for i in range(16)])), 5)
    (p, sr), (q, _) = audio(f), audio(g)
    if p is not None and q is not None: n = min(p.shape[-1], q.shape[-1]); o["logmel_l1"] = round(float(np.abs(logmel(p[..., :n], sr) - logmel(q[..., :n], sr)).mean()), 5)
    return o
rows = []
for s in (1, 2, 3):
    for n in ("fox", "boat"):
        F = {k: D / f"{k}_{n}_{s}.mp4" for k in (f"P{s}", f"M{s}", "A", "N")}
        if all(f.exists() for f in F.values()): rows.append({"clip": f"{n} {s}", "lora": dist(F[f"P{s}"], F[f"M{s}"]), "plain": dist(F["A"], F["N"])}); print("ROW", json.dumps(rows[-1]), flush = True)
res = {"rows": rows, "metrics": {}}; rng = np.random.default_rng(0)
for m in ("lpips", "logmel_l1", "psnr_db"):
    if not rows or any(m not in x[k] for x in rows for k in ("lora", "plain")): res["metrics"][m] = None; continue
    l, q = (np.array([x[k][m] for x in rows]) for k in ("lora", "plain")); d = (l - q) * (-1 if m == "psnr_db" else 1); b = np.mean(d[rng.integers(0, len(d), (20000, len(d)))], 1); far = float(l.mean() / q.mean()) if m != "psnr_db" else None
    res["metrics"][m] = {"lora": round(float(l.mean()), 4), "plain": round(float(q.mean()), 4), "worse_by": round(float(d.mean()), 4), "ci95": [round(float(v), 4) for v in np.percentile(b, (2.5, 97.5))], "ratio": far and round(far, 3), "pass": bool(d.mean() <= 0 or (np.percentile(b, 2.5) <= 0 and (d.mean() <= 1.0 if far is None else far <= 1.15)))}
(D / "r21n_score.json").write_text(json.dumps(res, indent = 1)); print("SCORE", json.dumps(res["metrics"]), flush = True); sys.exit(0 if len(rows) == 6 and all(res["metrics"].values()) else 3)
