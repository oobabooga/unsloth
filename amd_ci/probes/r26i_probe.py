#!/usr/bin/env python3
"""Requests of 4 against singles and the first clip against later ones on gfx1151. Plan words MODEL:ARM, all on the head tree; MODEL:fetch only downloads and loads."""
import argparse, json, os, signal, subprocess, sys, threading, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--plan", default = ""); p.add_argument("--limit-min", type = float, default = 60)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; H = Path(__file__).resolve().parent / "r26i"
tmp = Path(os.environ.get("RUNNER_TEMP") or os.environ.get("TMPDIR") or ".") / "r26i"; tmp.mkdir(parents = True, exist_ok = True); save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
KEEP = ("PIC ", "STATUS", "CLIP ", "KERNELS", "WAIT ", "Error", "ROCm flash", "rows_alone", "rows render", "conv3d variants", "child exited", "cfg_batch"); tree = Path(os.path.abspath(a.checkout)) / "studio" / "backend"
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}; hf = str(tmp / "hf"); os.environ["HF_HOME"] = hf; os.environ.pop("HF_HUB_CACHE", None)
os.environ.setdefault("HUBPIN_MIRROR", os.environ.get("HF_ENDPOINT") or ""); sys.path.insert(0, str(H)); import hubpin
env.update(HF_HOME = hf, HF_HUB_CACHE = hf + "/hub", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", UNSLOTH_IS_PRESENT = "1", PYTHONUNBUFFERED = "1")
ARMS = {"serial": {}, "batch": {"UNSLOTH_DIFFUSION_FLUX3_ROWS_SERIAL": "0"}, "on": {}, "off": {"UNSLOTH_DIFFUSION_ROCM_FLASH_ROWS": "0"}, "cold": {}, "held": {}, "fetch": {}}
failed = set()
for i, word in enumerate(w for w in a.plan.split(",") if w and a.state == "head"):
    model, arm = word.split(":"); tag = f"{i}_{model}_{arm}"; lf = out.parent / f"log_{tag}.txt"; jf = out.parent / f"{tag}.json"; left = T0 + 60 * a.limit_min - time.time()
    if left < 120 or model in failed: r["runs"].append({"word": word, "cut": "no time left" if left < 120 else "the model did not load"}); save(); continue
    home = tmp / (f"home_{tag}" if model == "w" else "home"); e = {**env, **ARMS[arm], "UNSLOTH_STUDIO_HOME": str(home), "HF_ENDPOINT": hubpin.start() if arm == "fetch" else hubpin.HUB, "PYTHONPATH": os.pathsep.join([str(tree), *filter(None, [os.environ.get("PYTHONPATH")])])}
    if model == "w":
        e["TRITON_CACHE_DIR"] = str(home / "triton")      # every start of this model begins without a built kernel
        if arm == "off": e.pop("UNSLOTH_DIFFUSION_ROCM_FLASH_ROWS"); e["UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D"] = "0"
    late, had = [], sum(v["bytes"] for v in hubpin.cache_state().values())
    with open(lf, "w", encoding = "utf-8", buffering = 1) as f:
        q = subprocess.Popen([sys.executable, str(H / "arm.py"), model, arm, str(out.parent), tag], env = e, cwd = tree, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", start_new_session = True)
        w = threading.Timer(min(left, 1500), lambda: (late.append(1), os.killpg(q.pid, signal.SIGKILL))); w.daemon = True; w.start()
        for line in q.stdout:
            f.write(line)
            if any(k in line for k in KEEP): print(line.rstrip()[:420], flush = True)
        rc = q.wait(); w.cancel()
    try: os.killpg(q.pid, signal.SIGKILL)
    except OSError: pass
    x = json.loads(jf.read_text(encoding = "utf-8")) if jf.exists() else {"error": "no result: " + lf.read_text(encoding = "utf-8", errors = "replace")[-900:]}
    if late: x["error"] = "time limit"
    x.update(word = word, rc = rc, fetched_mib = round((sum(v["bytes"] for v in hubpin.cache_state().values()) - had) / 2**20, 1)); r["runs"].append(x); save()
    if arm == "fetch":
        x["sha_checked"], x["sha_wrong"] = hubpin.check_sha(T0 - 5); print("FETCH", word, x["fetched_mib"], "MiB, sha256 checked", x["sha_checked"], "wrong", x["sha_wrong"], flush = True); save()
        if x["sha_wrong"] or not x.get("done"): failed.add(model)
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min")
