"""leanrun.py BACKEND OUT PAIRS: seq.py with UNSLOTH_STUDIO_LEAN_IMPORTS=0 against 1, mirrored, fresh processes; same tree, same script."""
import json, os, re, subprocess as sp, sys
from pathlib import Path
B, OUT, N = str(Path(sys.argv[1]).resolve()), Path(sys.argv[2]).resolve(), int(sys.argv[3]); OUT.mkdir(parents = True, exist_ok = True); (OUT / "home").mkdir(exist_ok = True); S = str(Path(__file__).with_name("leanseq.py"))
SIDE = os.environ.get("SIDECAR") or str(OUT / "sidecar")
E = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "PYTHONPATH")}
E.update(UNSLOTH_STUDIO_HOME = str(OUT / "home"), PYTHONUTF8 = "1", PYTHONIOENCODING = "utf-8", SIDECAR = SIDE)
if not Path(SIDE).exists():
    q = sp.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", SIDE, "transformers==5.15.1", "huggingface_hub==1.8.0", "tiktoken"], capture_output = True, text = True)
    if q.returncode: q = sp.run(["uv", "pip", "install", "-q", "--python", sys.executable, "--no-deps", "--target", SIDE, "transformers==5.15.1", "huggingface_hub==1.8.0", "tiktoken"], capture_output = True, text = True)
    print("SIDECAR rc", q.returncode, flush = True)
D = {}
def go(kind, lean, keep = True):
    q = sp.run([sys.executable, S, B, kind, "plain", "x"], env = {**E, "UNSLOTH_STUDIO_LEAN_IMPORTS": lean}, capture_output = True, text = True, encoding = "utf-8", errors = "replace"); m = re.search(r"^SEQ (.*)$", q.stdout, re.M); h = re.search(r"^HEAVY (.*)$", q.stdout, re.M)
    if not m or not h: return print("FAILED", kind, lean, q.stderr[-1500:], flush = True)
    p = json.loads(m[1])["parts"]; h = json.loads(h[1]); s = next((x[1] for x in p if x[0] == "LOAD SUM"), None) or round(sum(x[1] for x in p if isinstance(x[1], float)), 3)
    print("RUN", kind, "lean" if lean == "1" else "stock", s, json.dumps(h), json.dumps(p), flush = True)
    if keep: D.setdefault((kind, lean), []).append((s, h["modules"], h["rss_mib"]))
for k in ("klein", "worker"): go(k, "0", False); go(k, "1", False)
for i in range(N):
    for k in ("klein", "worker", "qwen", "ltx"):
        for x in ("01" if i % 2 == 0 else "10"): go(k, x)
for (k, x), v in sorted(D.items()): print("SUM", k, "lean " if x == "1" else "stock", "s", sorted(a[0] for a in v), "modules", sorted({a[1] for a in v}), "MiB", sorted(a[2] for a in v), flush = True)
print("SEQ_DONE", flush = True)
