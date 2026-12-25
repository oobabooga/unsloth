#!/usr/bin/env python3
"""Text layers of INT8 image models: error of the first text layers (err:MODEL) and pictures (pic:MODEL:ARM:COUNT). Plan: words separated by commas."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--plan", default = "")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "runs": []}; H = Path(__file__).resolve().parent / "r24f"
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r24f"; tmp.mkdir(parents = True, exist_ok = True); LIMIT = float(os.environ.get("R24F_LIMIT_MIN", "180"))
if a.state == "head":
    be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}; hf = os.environ.get("R24F_HF") or str(tmp / "hf")
    env.update(HF_HOME = hf, HF_HUB_CACHE = hf + "/hub", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", UNSLOTH_IS_PRESENT = "1", PYTHONUNBUFFERED = "1", UNSLOTH_STUDIO_HOME = str(tmp / "home"), SAME_NOISE_SEED = "42", R24F_END = str(T0 + 60 * LIMIT))
    env["PYTHONPATH"] = os.pathsep.join([str(be), *filter(None, [os.environ.get("R24F_PYDEPS"), os.environ.get("PYTHONPATH")])])
    for word in a.plan.split(","):
        w = word.split(":"); tag = "_".join(w[1:3]) if w[0] == "pic" else w[0] + "_" + w[1]; lf = out.parent / f"log_{tag}.txt"; jf = out.parent / f"{tag}.json"
        cmd = f'"{H / "arm.py"}" {w[1]} {w[2]} "{out.parent}" {w[3]}' if w[0] == "pic" else f'"{H / ("text_range.py" if w[0] == "range" else "text_error.py")}" {w[1]} "{jf}"'
        subprocess.run(f'"{sys.executable}" {cmd} 2>&1 | tee "{lf}" | grep -E --line-buffered "SAMENOISE|PIC|ERR |STATUS|LOAD ERROR|text_input|Error|diffusion.loaded"', shell = True, cwd = be, env = env)
        r["runs"].append(json.loads(jf.read_text()) if jf.exists() else {"error": "no result: " + lf.read_text(errors = "replace")[-900:]}); r["runs"][-1].update(word = word, at_end_min = round((time.time() - T0) / 60, 1)); out.write_text(json.dumps(r, indent = 1))
r["min"] = round((time.time() - T0) / 60, 1); out.write_text(json.dumps(r, indent = 1)); print("done", r["min"], "min")
