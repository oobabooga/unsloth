#!/usr/bin/env python3
"""MiniMax-H3-Image on one state's tree, a fresh process per arm. Observes only.
arms: free (no limit), auto17 / int817 (UNSLOTH_H3_IMAGE_VRAM_GB=17; Auto / explicit int8), off17 (auto17 with UNSLOTH_H3_IMAGE_RDNA_STREAM=0)."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
for n in ("state", "checkout", "out"):
    ap.add_argument("--" + n, required = True)
ap.add_argument("--base", default = "auto32")
ap.add_argument("--head", default = "auto32,int832")
a, _ = ap.parse_known_args()
HERE = Path(__file__).resolve().parent
out = Path(a.out).resolve(); work = out.parent / f"arms_{a.state}"; work.mkdir(parents = True, exist_ok = True)
rt = Path(os.environ.get("RUNNER_TEMP") or out.parents[1])
env0 = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")}
env0.update(HF_HOME = str(rt / "h3irs_hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1",
            UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(rt / f"h3irs_home_{a.state}"))
root = str(Path(a.checkout).resolve() / "studio" / "backend")
obs = {"state": a.state, "arms": {}}
names = a.base if a.state == "base" else a.head
for arm in [x for x in names.split(",") if x and x != "none"]:
    env = dict(env0)
    if arm.endswith("17"):
        env["UNSLOTH_H3_IMAGE_VRAM_GB"] = "17"
    ball = None
    if arm.endswith("32"):
        # a 32 GB PC with a 16 GB card: 27 GB of RAM free for Studio, plus the 17 GB this iGPU's budget takes out of the same RAM
        env.update(UNSLOTH_H3_IMAGE_VRAM_GB = "16", UNSLOTH_H3_IMAGE_HOST_GB = "27")
        ready = work / f"{arm}.ballast.json"
        if ready.exists():
            ready.unlink()
        ball = subprocess.Popen([sys.executable, str(HERE / "h3irs_ballast.py"), "--avail", "44", "--ready", str(ready)])
        t = time.time()
        while not ready.exists() and time.time() - t < 600 and ball.poll() is None:
            time.sleep(1)
        time.sleep(1)
    if arm.startswith("off"):
        env["UNSLOTH_H3_IMAGE_RDNA_STREAM"] = "0"
    res, log = work / f"{arm}.json", work / f"{arm}.log"
    cmd = [sys.executable, "-u", str(HERE / "h3irs_arm.py"), "--root", root, "--out", str(res), "--images", "4" if arm in ("free", "auto17", "auto32") else "2",
           "--stop", "1" if arm == "auto17" else "0"] + (["--quant", "int8"] if arm.startswith("int8") else [])
    t = time.time()
    with open(log, "wb") as fh:
        try:
            rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, cwd = root, timeout = 3600).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    b = {}
    if ball is not None:
        b = json.loads(ready.read_text()) if ready.exists() else {"failed": ball.poll()}
        ball.kill(); ball.wait()
    r = json.loads(res.read_text(encoding = "utf-8")) if res.exists() else {"verdict": "missing"}
    text = log.read_text(encoding = "utf-8", errors = "replace")
    r.update(rc = rc, ballast = b, wall_s = round(time.time() - t, 1), hf_gb = round(sum(f.stat().st_size for f in (rt / "h3irs_hf").rglob("*") if f.is_file() and not f.is_symlink()) / 1e9, 1),
             keylines = [x[-420:] for x in text.splitlines() if any(k in x for k in ("placement=", "native W8A8 Linears", "INT8-ConvRot", "streams", "fallback", "refus", "h3_image_dit"))][:16])
    if r["verdict"] != "ok":
        r["tail"] = text[-2500:]
    obs["arms"][arm] = r
    out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    time.sleep(5)
out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
shutil.rmtree(rt / f"h3irs_home_{a.state}", ignore_errors = True)
