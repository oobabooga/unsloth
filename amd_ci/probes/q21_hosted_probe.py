#!/usr/bin/env python3
"""Probe: how one Studio tree loads Qwen-Image-2.1-Turbo when only the hosted-file gate sees the card as gfx1201.

Kernels, tiles, compile and memory planning stay the real gfx1151 card's. Each load is a fresh process:
fetch (untimed), first (fresh Studio home), later (same home), and at head the kill switch arm."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

CHILD = r'''
import hashlib, json, logging, os, sys, time
sys.path.insert(0, os.environ["Q21_SRC"])
out, png = os.environ["Q21_OUT"], os.environ["Q21_PNG"]
rec = {"hits": 0}
try:
    import torch
    rec.update(hip = torch.version.hip, gpu = torch.cuda.is_available())
    from core.inference import rocm_bf16
    real = rocm_bf16._device_gfx_arch
    def spoof(*a, **k):
        if sys._getframe(1).f_globals.get("__name__", "").endswith("diffusion_rocm_hosted_int8"):
            rec["hits"] += 1
            return "gfx1201"
        return real(*a, **k)
    rec["real_arch"] = real(torch, 0)
    rocm_bf16._device_gfx_arch = spoof
    from core.inference import diffusion as D
    assert os.path.realpath(D.__file__).startswith(os.path.realpath(os.environ["Q21_SRC"])), D.__file__
    b = D.get_diffusion_backend()
    t = time.time()
    b.begin_load("Qwen/Qwen-Image-2.1-Turbo", model_kind = "pipeline")
    while True:
        p = b.load_progress()
        if p.get("phase") in ("ready", "error"):
            break
        if time.time() - t > 3000:
            raise TimeoutError(str(p))
        time.sleep(0.1)
    rec["load_s"] = round(time.time() - t, 2)
    if p.get("phase") == "error":
        raise RuntimeError(p.get("error"))
    s = b.status()
    rec["status"] = {k: str(s.get(k)) for k in ("transformer_quant", "offload_policy", "speed_optims", "text_encoder_quant")}
    rec["resolved"] = json.loads(json.dumps(s.get("resolved"), default = str))
    if os.environ.get("Q21_RENDER") == "1":
        d = s.get("generation_defaults") or {}
        kw = dict(prompt = "a red fox sitting on a mossy rock in a misty pine forest, morning light", width = 1024,
                  height = 1024, steps = int(d.get("steps") or 8), guidance = float(d.get("guidance") or 1.0), seed = 7)
        rec["gen"] = {k: kw[k] for k in ("steps", "guidance")}
        times = []
        for i in range(2):
            t = time.time(); r = b.generate(**kw); times.append(round(time.time() - t, 2))
            im = r["images"][0]
            if i == 0:
                im.save(png); rec["sha"] = hashlib.sha256(im.tobytes()).hexdigest()
        rec["render_s"] = times
    rec["peak_mib"] = torch.cuda.max_memory_allocated() // 2**20
except BaseException as e:
    import traceback
    rec["error"] = f"{type(e).__name__}: {e}"; traceback.print_exc()
json.dump(rec, open(out, "w"), default = str)
os._exit(0)
'''

def tree_files(root):
    res = {}
    for p in Path(root).glob("hub/models--*/snapshots/*/**/*.safetensors"):
        rel = str(p).split("hub/models--", 1)[1].split("/", 1)
        res[rel[0] + "/" + rel[1].split("/", 2)[2]] = p.stat().st_size
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    a, _ = ap.parse_known_args()
    obs = {"runs": {}}
    work = Path(os.environ.get("AMD_CI_WORK", ".")).resolve() / f"q21_{a.state}"
    work.mkdir(parents = True, exist_ok = True)
    child = work / "child.py"; child.write_text(CHILD, encoding = "utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("CI", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    env.update(HF_HOME = str(work / "hf"), Q21_SRC = str(Path(a.checkout).resolve() / "studio" / "backend"),
               HF_HUB_DOWNLOAD_TIMEOUT = "300", PYTHONUTF8 = "1")
    env.pop("HF_HUB_CACHE", None)
    arms = [("fetch", "h0", False, {}), ("first", "h1", True, {}), ("later", "h1", True, {})]
    if a.state == "merge":
        arms = arms[:1]
    if a.state == "head":
        arms.append(("kill", "h2", True, {"UNSLOTH_ROCM_QWEN21_DISCRETE_HOSTED_INT8": "0"}))
    for name, home, render, extra in arms:
        if name in ("fetch",):
            shutil.rmtree(work / home, ignore_errors = True)
        h = work / home; h.mkdir(exist_ok = True)
        o = work / f"{name}.json"
        e = {**env, **extra, "UNSLOTH_STUDIO_HOME": str(h), "Q21_OUT": str(o),
             "Q21_PNG": str(a.out.parent / f"{a.state}_{name}.png"), "Q21_RENDER": "1" if render else "0"}
        t = time.time(); log = a.out.parent / f"q21_{a.state}_{name}.log"
        with open(log, "wb") as f:
            try:
                rc = subprocess.run([sys.executable, str(child)], env = e, cwd = work, stdout = f, stderr = f, timeout = 3600).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        r = json.loads(o.read_text()) if o.exists() else {"error": "no output"}
        txt = log.read_text(encoding = "utf-8", errors = "replace")
        r.update(rc = rc, wall_s = round(time.time() - t, 1), hosted_seed = "seeded the int8 denoiser" in txt,
                 lines = [x[:300] for x in txt.splitlines() if "prequant" in x or "transformer_quant" in x][:25],
                 home_mib = sum(p.stat().st_size for p in h.rglob("*") if p.is_file() and not p.is_symlink()) // 2**20,
                 files = tree_files(work / "hf"))
        obs["runs"][name] = r
        a.out.write_text(json.dumps(obs, default = str))
        print(a.state, name, {k: r.get(k) for k in ("load_s", "render_s", "hosted_seed", "home_mib", "error")}, flush = True)
    shutil.rmtree(work, ignore_errors = True)
main()
