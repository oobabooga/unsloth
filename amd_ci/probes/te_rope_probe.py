#!/usr/bin/env python3
"""Probe: Ideogram 4 fp8 text encoder. base: the position table after a load. head: features against the fp32 encoder, then pictures if closer."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "te_rope"; REPO = "unsloth/ideogram-4-fp8"
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); be = Path(a.checkout).resolve() / "studio" / "backend"
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "te_rope"; work = tmp / f"work_{a.state}"; work.mkdir(parents = True, exist_ok = True); r = {"state": a.state}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", IDEO_REPO = REPO,
           STUDIO_PYTHON = sys.executable, STUDIO_BACKEND = str(be), UNSLOTH_STUDIO_HOME = str(tmp / f"home_{a.state}"), PYTHONPATH = str(be), FIT_S = "5400", NATIVE_N = "1", RENDER_BUDGET_S = "6300")
TAB = """import sys, json, torch; sys.path.insert(0, %r)
from core.inference import diffusion_ideogram4 as ide
m = ide.load_ideogram4_text_encoder(%r, torch.bfloat16); print("TAB", json.dumps({n: str(b.dtype) for n, b in m.named_buffers() if n.endswith("inv_freq")}))""" % (str(be), REPO)
try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    q = subprocess.run([sys.executable, "-c", f"from huggingface_hub import snapshot_download as s\nimport time\nfor i in range(6):\n    try: print(s({REPO!r}, token = False, ignore_patterns = ['assets/*', 'ideogram-4-text_encoder-FP8*'])); break\n    except Exception as e: print(repr(e)[:300]); time.sleep(20)\nelse: raise SystemExit(3)"], env = env, capture_output = True, text = True, timeout = 5400)
    r["fetch_rc"] = q.returncode; r["fetch"] = q.stdout[-400:]
    q = subprocess.run([sys.executable, "-c", TAB], env = env, cwd = be, capture_output = True, text = True, timeout = 1800); l = [x for x in q.stdout.splitlines() if x.startswith("TAB ")]
    r["table"] = json.loads(l[0][4:]) if l else None
    if not l: r["table_err"] = q.stderr[-800:]
    if a.state == "head":
        log = out.with_name("te_rope_job.log")
        with open(log, "w") as f: r["job_rc"] = subprocess.run([sys.executable, "-u", str(H / "job.py")], env = env, cwd = work, stdout = f, stderr = subprocess.STDOUT, timeout = 8400).returncode
        r["job_tail"] = log.read_text(errors = "replace")[-1500:]
        for f in ("te.json", "score.json", "render.json", "sheet_main_fix_ref.jpg"):
            if (work / "out" / f).is_file(): shutil.copy(work / "out" / f, out.with_name(f))
        for f in (work / "out" / "png").glob("*.png"):
            from PIL import Image
            Image.open(f).convert("RGB").save(out.with_name(f.stem + ".jpg"), quality = 90)
        for k in ("te", "score"):
            f = work / "out" / f"{k}.json"; r[k] = json.loads(f.read_text()) if f.is_file() else None
except Exception as e: r["error"] = repr(e)[:800]
out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); print(json.dumps(r)[:4000])
