#!/usr/bin/env python3
"""Qwen-Image 2512 and Qwen-Image-Edit 2511: the 4-bit GGUFs computed as on a card without bf16: float32 against float16 multiplies, one starting noise. Plan: model:arm:pictures words (0+4+7)."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--plan", default = "")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "runs": []}; H = Path(__file__).resolve().parent / "r21u"
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r21u"; tmp.mkdir(parents = True, exist_ok = True); LIMIT = float(os.environ.get("R21U_LIMIT_MIN", "180"))
if a.state == "head":
    be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}; hf = os.environ.get("R21U_HF") or str(tmp / "hf")
    env.update(HF_HOME = hf, HF_HUB_CACHE = hf + "/hub", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", UNSLOTH_DIFFUSION_CFG_BATCH = "0", UNSLOTH_IS_PRESENT = "1", UNSLOTH_STUDIO_ROCM_BF16 = "0", UNSLOTH_DIFFUSION_ADALN_PRECOMPUTE = "1", PYTHONUNBUFFERED = "1", UNSLOTH_STUDIO_HOME = str(tmp / "home"), SAME_NOISE_SEED = "42", R21U_END = str(T0 + 60 * LIMIT))
    env["PYTHONPATH"] = os.pathsep.join([str(be), *filter(None, [os.environ.get("R21U_PYDEPS"), os.environ.get("PYTHONPATH")])])
    for word in a.plan.split(","):
        model, arm, n = word.split(":"); env["UNSLOTH_STUDIO_HOME"] = str(tmp / f"home_{model}_{arm}"); lf = out.parent / f"log_{model}_{arm}.txt"
        rc = subprocess.run(f'"{sys.executable}" "{H / "arm.py"}" {model} {arm} "{out.parent}" {n} 2>&1 | tee "{lf}" | grep -E --line-buffered "SAMENOISE|PIC|PATH|STATUS|LOAD ERROR|gguf_fp16|fp16_attention|dtype_promoted|adaln|VOID|Error|diffusion.loaded|learned activation"', shell = True, cwd = be, env = env).returncode
        jf = out.parent / f"{model}_{arm}.json"; r["runs"].append(json.loads(jf.read_text()) if jf.exists() else {"model": model, "arm": arm, "error": "no result"}); r["runs"][-1]["at_end_min"] = round((time.time() - T0) / 60, 1); r["runs"][-1]["asked"] = len(n.split("+")); out.write_text(json.dumps(r, indent = 1))
r["min"] = round((time.time() - T0) / 60, 1); out.write_text(json.dumps(r, indent = 1)); print("done", r["min"], "min")
