#!/usr/bin/env python3
"""FLUX.2 klein 4B in INT8 on gfx1151, main (wo) against the change (on). Plan, words separated by commas:
pic:ARM:COUNT  one load, two warm pictures, COUNT pictures (ARM ref, wo, on; a digit at the end names a repeat)
first:ARM      new Studio home: load + 2 pictures in a new process, then the same again on the used home
lora:ARM       picture, with LoRA, without; then a load that names the LoRA"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--plan", default = "")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; H = Path(__file__).resolve().parent / "r24r"
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r24r"; tmp.mkdir(parents = True, exist_ok = True); LIMIT = float(os.environ.get("R24R_LIMIT_MIN", "180")); WIN = os.name == "nt"
KEEP = ("SAMENOISE 0", "PIC", "STATUS", "LOAD ERROR", "Error", "diffusion.loaded", "RDNA Triton", "hosted", "LORA", "tile race")
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")


def run(cmd, env, cwd, log):
    with open(log, "w", encoding = "utf-8") as f:
        q = subprocess.Popen(cmd, env = env, cwd = cwd, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, encoding = "utf-8", errors = "replace")
        for line in q.stdout:
            f.write(line)
            if any(k in line for k in KEEP): print(line.rstrip()[:300], flush = True)
        return q.wait()


if a.state == "head":
    head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; diff = next(H.parent.parent.rglob("r24r_core.diff"), None) or next(Path.cwd().rglob("r24r_core.diff"))
    base = tmp / "base"; shutil.rmtree(base, ignore_errors = True); shutil.copytree(head, base / "studio" / "backend", ignore = shutil.ignore_patterns("__pycache__", "node_modules"))
    text = diff.read_bytes().replace(b"\r\n", b"\n"); (tmp / "core.diff").write_bytes(text); crlf = b"\r\n" in (base / "studio/backend/core/inference/family_profile.py").read_bytes()
    if crlf:  # a Windows checkout may have CRLF: the copy goes back to LF
        for f in (base / "studio/backend/core/inference").glob("*.py"): f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n"))
    q = subprocess.run(["git", "apply", "-R", "--verbose", str(tmp / "core.diff")], cwd = base, capture_output = True, text = True, env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(tmp)}); r["reverse"] = (q.returncode, q.stderr[-600:]); print("reverse apply", r["reverse"], flush = True)
    trees = {"wo": base / "studio" / "backend", "on": head}; mark = lambda d: "rdna_explicit_w8a8_variants" in (d / "core/inference/family_profile.py").read_text(encoding = "utf-8")
    r["marks"] = {k: mark(d) for k, d in trees.items()}; assert r["marks"] == {"wo": False, "on": True}, r
    env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k != "UNSLOTH_NATIVE_INT8_ACT"}; hf = os.environ.get("R24R_HF") or str(tmp / "hf")
    env.update(HF_HOME = hf, HF_HUB_CACHE = hf + "/hub", HF_ENDPOINT = "https://huggingface.co", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", UNSLOTH_IS_PRESENT = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", SAME_NOISE_SEED = "42", R24R_END = str(T0 + 60 * LIMIT))
    for word in a.plan.split(","):
        kind, arm, *n = word.split(":"); tree = trees["wo" if arm.startswith(("wo", "ref")) else "on"]; steps = ("cold", "warm") if kind == "first" else ("",)
        home = tmp / ("home_" + word.replace(":", "_") if kind != "pic" else "home_pic_" + ("wo" if tree != head else "on")); kind != "pic" and shutil.rmtree(home, ignore_errors = True)
        for step in steps:
            tag = "_".join(x for x in (kind, arm, step) if x); jf = out.parent / f"{tag}.json"; lf = out.parent / f"log_{tag}.txt"; t = time.time()
            e = {**env, "UNSLOTH_STUDIO_HOME": str(home), "PYTHONPATH": os.pathsep.join([str(tree), *filter(None, [os.environ.get("R24R_PYDEPS"), os.environ.get("PYTHONPATH")])])}
            if kind == "pic": e.update(UNSLOTH_DIFFUSION_PREQUANT_CACHE = "0", UNSLOTH_DIFFUSION_NATIVE_CACHE_RESIDENT = "0")
            else: e.update(AMD_COMGR_CACHE_DIR = str(home / "comgr"))
            rc = run([sys.executable, str(H / "arm.py"), kind, arm, str(out.parent), (n or ["2"])[0], tag], e, tree, lf)
            x = json.loads(jf.read_text(encoding = "utf-8")) if jf.exists() else {"error": "no result: " + lf.read_text(encoding = "utf-8", errors = "replace")[-900:]}
            x.update(word = word, step = step, rc = rc, process_s = round(time.time() - t, 1), at_end_min = round((time.time() - T0) / 60, 1)); r["runs"].append(x); save()
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min")
