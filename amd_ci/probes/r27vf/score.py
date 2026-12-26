"""LPIPS and pixel differences of clip pairs, raw frames and mp4. argv: DIR OUT_JSON LPIPS_DIR; DIR/pairs.json = [[name, a, b], ...], files a.raw / a.mp4 (raw: uint8 frames x H x W x 3, shape in a.json)"""
import json, os, sys
from pathlib import Path
sys.path.append(sys.argv[3]); D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
import av, lpips, numpy as np, torch
torch.set_grad_enabled(False); dev = "cuda" if torch.cuda.is_available() else "cpu"; L = lpips.LPIPS(net = "alex", verbose = False).to(dev).eval(); R = {}
def raw(n): return torch.from_numpy(np.fromfile(D / f"{n}.raw", dtype = np.uint8).reshape(json.loads((D / f"{n}.json").read_text())["shape"]))
def mp4(n):
    with av.open(str(D / f"{n}.mp4")) as c: return torch.from_numpy(np.stack([f.to_ndarray(format = "rgb24") for f in c.decode(video = 0)]))
def score(a, b):
    assert a.shape == b.shape, (a.shape, b.shape); l, mx, se, ad, ch = [], 0, 0.0, 0.0, 0
    for j in range(len(a)):
        x, y = (t[j].to(dev).permute(2, 0, 1)[None].float() for t in (a, b)); d = (x - y).abs(); mx = max(mx, int(d.max())); se += float((d**2).mean()); ad += float(d.mean()); ch += float((d > 0).float().mean()); l.append(float(L(x / 127.5 - 1, y / 127.5 - 1)))
    n = len(a); return {"frames": n, "same": mx == 0, "lpips mean": round(sum(l) / n, 6), "lpips worst frame": round(max(l), 6), "max": mx, "mean": round(ad / n, 4), "values changed %": round(100 * ch / n, 2), "psnr": round(float(10 * np.log10(255**2 / max(se / n, 1e-9))), 2)}
for name, a, b in json.loads((D / "pairs.json").read_text()):
    r = R[name] = {}
    try: x, y = (json.loads((D / f"{n}.json").read_text()) for n in (a, b)); r["latents same"] = bool(x["latents"]) and x["latents"] == y["latents"]; r["latent chunks"] = [len(x["latents"]), len(y["latents"])]
    except Exception as e: r["error latents"] = repr(e)[:200]  # noqa: BLE001
    for k, f in (("raw", raw), ("mp4", mp4)):
        try: r[k] = score(f(a), f(b))
        except Exception as e: r["error " + k] = repr(e)[:300]  # noqa: BLE001
    OUT.write_text(json.dumps(R, indent = 1), encoding = "utf-8"); print("SCORE", name, json.dumps(r), flush = True)
sys.stdout.flush(); os._exit(0)
