"""Per state: Studio Z-Image-Turbo / MOSS-Image int8 (hosted ConvRot, native RDNA W8A8 when the arm opts in) renders on
this state's checkout, one fresh process (and Studio home) per arm, arms from --arms (JSON list) in order; an arm runs
only in the states it names. Models download once per job into a shared HF cache outside the uploaded out dir (public
repos, every HF token variable dropped). --smoke: only the arms marked "smoke", 2 steps at 512, one timed render (two
for a toggle arm), no warm-up. In the head state, after its arms: per render, max abs pixel diff against the base arm
the arm names as "ref" (same prompt / seed / size). Observes only; JSON to --out (rewritten after every arm)."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--arms", required = True)
ap.add_argument("--smoke", action = "store_true")
ap.add_argument("--arm-timeout", type = float, default = 3600)
a = ap.parse_args()
here = Path(__file__).resolve().parent
arms_file = Path(a.arms) if os.path.isabs(a.arms) else here / "zmr" / a.arms
arms = json.loads(arms_file.read_text(encoding = "utf-8"))
if a.smoke:
    arms = [dict(x, steps = 2, warm = 0, warm_steps = 2, width = 512, height = 512,
                 timed = 2 if x.get("toggle") else 1) for x in arms if x.get("smoke")]
worker = here / "zmr" / "worker.py"
prompts = here / "zmr" / "prompts.json"
backend = str(Path(a.checkout) / "studio" / "backend")
work = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or tempfile.gettempdir())
a.out.parent.mkdir(parents = True, exist_ok = True)
hf = work / "zmr_hf"
hf.mkdir(parents = True, exist_ok = True)
obs = {"state": a.state, "checkout": a.checkout, "arms": {}, "order": [], "smoke": a.smoke, "t0": time.time()}


def write():
    obs["elapsed_s"] = round(time.time() - obs["t0"], 1)
    a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")


def img_dir(state, name):
    return a.out.parent / f"zmr_img_{state}_{name}"


for arm in arms:
    if a.state not in arm.get("states", ["base", "head"]):
        continue
    name = arm["name"]
    out = a.out.parent / f"zmr_{a.state}_{name}.json"
    home = work / f"zmr_home_{a.state}_{name}"
    if home.exists():
        shutil.rmtree(home, ignore_errors = True)
    env = {k: v for k, v in os.environ.items()
           if k not in ("CI", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN",
                        "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    env["HF_HOME"] = str(hf)
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    # one Triton cache per state (the first arm pays the JIT), one Inductor cache per arm (no cross-arm graph reuse)
    env["TRITON_CACHE_DIR"] = str(work / f"zmr_triton_{a.state}")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(work / f"zmr_inductor_{a.state}_{name}")
    env.update({k: str(v) for k, v in (arm.get("env") or {}).items()})
    cmd = [a.python, str(worker), "--backend", backend, "--family", arm["family"], "--model", arm["model"],
           "--speed", arm["speed"], "--steps", str(arm["steps"]), "--guidance", str(arm["guidance"]),
           "--width", str(arm.get("width", 1024)), "--height", str(arm.get("height", 1024)),
           "--prompts", str(prompts), "--timed", str(arm.get("timed", 4)), "--warm", str(arm.get("warm", 1)),
           "--warm-steps", str(arm.get("warm_steps", 3)), "--home", str(home),
           "--img-dir", str(img_dir(a.state, name)), "--out", str(out)]
    if arm.get("te_quant"):
        cmd += ["--te-quant", str(arm["te_quant"])]
    if arm.get("toggle"):
        cmd.append("--toggle")
    t = time.time()
    try:
        with open(a.out.parent / f"zmr_{a.state}_{name}.log", "w", encoding = "utf-8") as logf:
            p = subprocess.run(cmd, env = env, stdout = logf, stderr = subprocess.STDOUT, timeout = a.arm_timeout)
        rc = p.returncode
    except Exception as e:  # noqa: BLE001
        rc = repr(e)
    try:
        r = json.loads(out.read_text(encoding = "utf-8"))
    except Exception as e:  # noqa: BLE001
        r = {"read_error": repr(e)}
    r["rc"], r["arm_wall_s"], r["arm"] = rc, round(time.time() - t, 1), arm
    obs["arms"][name] = r
    obs["order"].append(name)
    shutil.rmtree(home, ignore_errors = True)
    write()


def pixel_diffs():
    """Max abs pixel diff of every render against the ref arm's first timed render (base state's images)."""
    try:
        import numpy as np
        from PIL import Image
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:200]}

    def first_timed(state, name):
        try:
            r = json.loads((a.out.parent / f"zmr_{state}_{name}.json").read_text(encoding = "utf-8"))
        except Exception:  # noqa: BLE001
            return None
        for x in r.get("renders", []):
            if x.get("timed") and x.get("images") and x["images"][0].get("file"):
                return img_dir(state, name) / x["images"][0]["file"]
        return None

    res = {}
    for name, r in obs["arms"].items():
        ref = (r.get("arm") or {}).get("ref")
        if not ref:
            continue
        ref_png = first_timed("base", ref)
        if ref_png is None or not ref_png.is_file():
            res[name] = {"ref": ref, "error": "no base image"}
            continue
        base_px = np.asarray(Image.open(ref_png).convert("RGB"), dtype = np.int16)
        per = []
        for x in r.get("renders", []):
            if not x.get("timed") or not x.get("images") or not x["images"][0].get("file"):
                continue
            png = img_dir(a.state, name) / x["images"][0]["file"]
            try:
                px = np.asarray(Image.open(png).convert("RGB"), dtype = np.int16)
                d = int(np.abs(px - base_px).max()) if px.shape == base_px.shape else f"shape {px.shape}"
            except Exception as e:  # noqa: BLE001
                d = repr(e)[:120]
            per.append({"tag": x.get("tag"), "mode": x.get("mode"), "max_abs": d})
        res[name] = {"ref": ref, "renders": per}
    return res


if a.state != "base":
    obs["pixel_diff_vs_base"] = pixel_diffs()
write()
