"""wansched_score.py CLIPS OUT TAG NAMES: LPIPS (alex, full size, every 4th frame) of every arm to both references, brightness, colour, sharpness and motion per clip, one sheet and one side-by-side clip per prompt."""
import json, subprocess, sys
from pathlib import Path
import numpy as np, torch, lpips
from PIL import Image, ImageDraw
C, OUT, TAG, NAMES = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], [x for x in sys.argv[4].split(",") if x]
W, H = 1280, 704; dev = "cuda" if torch.cuda.is_available() else "cpu"; net = lpips.LPIPS(net="alex", verbose=False).to(dev).eval(); LAB = {"ref5": "100 steps, shift 5", "ref8": "100 steps, shift 8", "s5": "20 steps, shift 5", "s8": "20 steps, shift 8 (today)", "other": "20 steps, other list", "again": "20 steps, shift 8, repeat"}
def frames(p):
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, H, W, 3)
t = lambda f: torch.from_numpy(f.copy()).to(dev).permute(2, 0, 1)[None].float() / 127.5 - 1
def dist(a, b):
    with torch.no_grad(): return [round(float(net(t(a[i]), t(b[i]))), 4) for i in range(0, min(len(a), len(b)), 4)]
def stats(f):
    lap, d, mean, std, prev = [], [], [], [], None
    for x in f:
        g = x.astype(np.float32).mean(2); mean.append(g.mean()); std.append(g.std()); lap.append(np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]).mean())
        if prev is not None: d.append(np.abs(g - prev).mean())
        prev = g
    d = d or [0.0]; return {"frames": len(f), "rgb": [round(float(x), 1) for x in f.mean((0, 1, 2))], "contrast": round(float(np.mean(std)), 1), "sharp": round(float(np.mean(lap)), 2), "motion": round(float(np.mean(d)), 2), "motion_max": round(float(np.max(d)), 2), "black_frames": int(sum(x < 3 for x in mean))}
R = {}
for n in NAMES:
    A = {a: frames(C / f"{n}__{a}.mp4") for a in LAB if (C / f"{n}__{a}.mp4").exists()}; r = {"stats": {a: stats(f) for a, f in A.items()}, "lpips": {}}
    for x, y in [("ref5", "ref8")] + [(a, q) for a in ("s5", "s8", "other") for q in ("ref5", "ref8")] + [("s5", "s8"), ("s8", "other"), ("s5", "other"), ("s8", "again")]:
        if x in A and y in A: L = dist(A[x], A[y]); r["lpips"][f"{x}-{y}"] = {"mean": round(float(np.mean(L)), 4), "per_frame": L}
    R[n] = r; print("WS_SCORE", n, json.dumps({k: v["mean"] for k, v in r["lpips"].items()}), flush=True); print("WS_STATS", n, json.dumps(r["stats"]), flush=True)
    rows = [a for a in LAB if a in A and a != "again"]; ix = [0, 10, 20, 30, 40]; w, h = 480, 264; S = Image.new("RGB", (w * len(ix), (h + 22) * len(rows)), "white"); d = ImageDraw.Draw(S)
    for j, a in enumerate(rows):
        q = "" if a.startswith("ref") else "   LPIPS to ref 5 / ref 8: %.3f / %.3f" % tuple(r["lpips"][f"{a}-{k}"]["mean"] for k in ("ref5", "ref8")); d.text((6, j * (h + 22) + 5), LAB[a] + q, fill="black")
        for k, i in enumerate(ix): S.paste(Image.fromarray(A[a][min(i, len(A[a]) - 1)]).resize((w, h), Image.LANCZOS), (k * w, j * (h + 22) + 22))
    S.save(OUT / f"sheet_{n}.jpg", quality=72)
    inp = sum((["-i", str(C / f"{n}__{a}.mp4")] for a in ("ref5", "s5", "s8", "other")), []); subprocess.run(["ffmpeg", "-y", "-v", "error", *inp, "-filter_complex", "[0:v]scale=640:352[a];[1:v]scale=640:352[b];[2:v]scale=640:352[c];[3:v]scale=640:352[d];[a][b][c][d]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0", "-c:v", "libx264", "-crf", "29", "-pix_fmt", "yuv420p", str(OUT / f"grid_{n}.mp4")], check=False)
json.dump(R, open(OUT / f"score_{TAG}.json", "w"), indent=1)
if NAMES:
    M = {k: round(float(np.mean([R[n]["lpips"][k]["mean"] for n in NAMES])), 4) for k in R[NAMES[0]]["lpips"] if all(k in R[n]["lpips"] for n in NAMES)}; print("WS_MEAN", json.dumps(M), flush=True)
    refs = M["ref5-ref8"]; near = min(M[f"{a}-{q}"] for a in ("s5", "s8", "other") for q in ("ref5", "ref8")); print("WS_REFS", refs, "closest 20-step arm", near, "converged" if refs < 0.5 * near else "NOT converged by the half rule", flush=True)
    for a, b in (("s5", "s8"), ("s5", "other"), ("s8", "other")):
        for q in ("ref5", "ref8"): w = sum(R[n]["lpips"][f"{a}-{q}"]["mean"] < R[n]["lpips"][f"{b}-{q}"]["mean"] for n in NAMES); print("WS_RULE", f"{a} against {b} to {q}: {M[f'{a}-{q}']} / {M[f'{b}-{q}']}, {a} closer on {w} of {len(NAMES)}", flush=True)
