#!/usr/bin/env python3
"""4-bit GGUF image models on a Radeon: 16-bit weights, the stored file and the file multiplied in INT8, one starting noise. Plan: model:arm:count words."""
import argparse, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan", default = "")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; H = Path(__file__).resolve().parent / "r26r"
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r26r"; tmp.mkdir(parents = True, exist_ok = True); LIMIT = float(os.environ.get("R26R_LIMIT_MIN", "185")); D = out.parent
WANT = re.compile(r"SAMENOISE|PIC |ARITH|STATUS|LOAD ERROR|LORA ERROR|TAKES|gguf_w8a8|VOID|Error|diffusion.loaded|parity probe|rdna")
if a.state == "head":
    be = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}; hf = str(tmp / "hf")
    env.update(HF_HOME = hf, HF_HUB_CACHE = hf + "/hub", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", UNSLOTH_IS_PRESENT = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_STUDIO_HOME = str(tmp / "home"), SAME_NOISE_SEED = "43", R26R_END = str(T0 + 60 * LIMIT))
    env["PYTHONPATH"] = os.pathsep.join([str(be), *filter(None, [os.environ.get("PYTHONPATH")])]); words = [w.split(":") for w in a.plan.split(",") if w]
    sys.path.insert(0, str(H)); mirror = os.environ.get("HUBPIN_MIRROR") or os.environ.get("HF_ENDPOINT") or ""; os.environ["HF_HOME"] = hf; os.environ["HF_HUB_CACHE"] = hf + "/hub"
    import hubpin
    env.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1"); r["mirror"] = bool(mirror); r["disk_free_gb"] = shutil.disk_usage(tmp).free >> 30; print("DISK free", r["disk_free_gb"], "GB, mirror set:", bool(mirror), flush = True)
    for k, (model, arm, n) in enumerate(words):
        with open(D / f"log_{model}_{arm}.txt", "w", encoding = "utf-8") as lf:
            q = subprocess.Popen([sys.executable, str(H / "arm.py"), model, arm, str(D), n], cwd = be, env = env, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, encoding = "utf-8", errors = "replace")
            for line in q.stdout:
                lf.write(line); lf.flush()
                if WANT.search(line): print(line[:600], end = "", flush = True)
            q.wait()
        jf = D / f"{model}_{arm}.json"; r["runs"].append(json.loads(jf.read_text()) if jf.exists() else {"model": model, "arm": arm, "error": f"no result, exit {q.returncode}"}); r["hub"] = hubpin.cache_state(); r["hub_log"] = hubpin.LOG[-60:]; r["runs"][-1].update(at_end_min = round((time.time() - T0) / 60, 1), asked = int(n)); out.write_text(json.dumps(r, indent = 1))
        if model not in [w[0] for w in words[k + 1:]]: [shutil.rmtree(g, ignore_errors = True) for g in (tmp / "hf" / "hub").glob("models--unsloth--*GGUF")]  # room for the next model
r["min"] = round((time.time() - T0) / 60, 1); out.write_text(json.dumps(r, indent = 1)); print("done", r["min"], "min")
