#!/usr/bin/env python3
"""Four pictures in one request against single pictures on gfx1151. Plan words MODEL:ARM: main = the base checkout, on = the change, off = the change switched off."""
import argparse, json, os, signal, subprocess, sys, threading, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--plan", default = ""); p.add_argument("--limit-min", type = float, default = 60)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; H = Path(__file__).resolve().parent / "r26be"
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r26be"; tmp.mkdir(parents = True, exist_ok = True); save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
KEEP = ("PIC", "STATUS", "Error", "ROCm flash", "vae_rows", "rows_alone", "int8_attention"); tree = Path(os.path.abspath(a.checkout)) / "studio" / "backend"
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}; hf = str(tmp / "hf")
env.update(HF_HOME = hf, HF_HUB_CACHE = hf + "/hub", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", UNSLOTH_IS_PRESENT = "1", PYTHONUNBUFFERED = "1")
fetched = set()
for i, word in enumerate(w for w in a.plan.split(",") if (w.split(":")[1] == "main") == (a.state == "base")):
    if a.state not in ("base", "head"): break
    model, arm = word.split(":"); tag = f"{a.state}{i}_{model}_{arm}"; lf = out.parent / f"log_{tag}.txt"; jf = out.parent / f"{tag}.json"; left = T0 + 60 * a.limit_min - time.time()
    if left < 120: r["runs"].append({"word": word, "cut": "no time left"}); save(); continue
    e = {**env, "UNSLOTH_STUDIO_HOME": str(tmp / f"home_{a.state}"), "PYTHONPATH": os.pathsep.join([str(tree), *filter(None, [os.environ.get("PYTHONPATH")])])}
    if arm == "off": e["UNSLOTH_DIFFUSION_ROCM_FLASH_ROWS"] = "0"
    if arm == "onrows": e["UNSLOTH_DIFFUSION_FLUX3_ROWS_SERIAL"] = "0"
    late = []
    with open(lf, "w", encoding = "utf-8", buffering = 1) as f:
        q = subprocess.Popen([sys.executable, str(H / "arm.py"), model, arm, str(out.parent), tag], env = e, cwd = tree, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", start_new_session = True)
        w = threading.Timer(min(left, 1500), lambda: (late.append(1), os.killpg(q.pid, signal.SIGKILL))); w.daemon = True; w.start()
        for line in q.stdout:
            f.write(line)
            if any(k in line for k in KEEP): print(line.rstrip()[:420], flush = True)
        rc = q.wait(); w.cancel()
    x = json.loads(jf.read_text(encoding = "utf-8")) if jf.exists() else {"error": "no result: " + lf.read_text(encoding = "utf-8", errors = "replace")[-900:]}
    if late: x["error"] = "time limit"
    x.update(word = word, rc = rc); r["runs"].append(x); save()
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min")
