#!/usr/bin/env python3
"""Probe: Studio diffusion on gfx1151 with the shipped Linux torch (2.11.0+rocm7.13.0, repo.amd.com/rocm/whl/gfx1151,
what install.sh --local picks) vs AMD's multi-arch 2.11.0+rocm7.14.x wheels, same Studio tree (observes only; judged
by criteria/rocm714.py).

head state only (base runs nothing: one tree, the variable is the wheel set):
  1. venv P = the job's Studio venv as install.sh built it; venv <tag> = a copy of it with the torch family
     (torch, torchvision, torchaudio, triton, rocm*, amd-torch*) uninstalled and reinstalled from
     repo.amd.com/rocm/whl-multi-arch as torch[device-gfx1151]==2.11.0+<tag> (the spec Studio's Windows path uses);
  2. round 0: one warm-up arm per venv (model download, Studio compile cache, Triton cache; reported, not timed);
  3. timed arms in ABBA order (--order), each a FRESH process on its venv's python: Studio DiffusionBackend.begin_load
     with Studio defaults, gen 1 (first render) + --gens repeated renders at the family's Studio default size / steps,
     fixed seeds per gen index (so every arm renders the same images); --extra-order arms carry an env tweak
     (e.g. P:tunableoff = UNSLOTH_DIFFUSION_ROCM_TUNABLEOP=0);
  4. qvae arms: Qwen-Image-2.1 VAE decode of a fixed 1024^2 latent (diffusers AutoencoderKLQwenImage, bf16);
  5. PSNR / pixel identity of every image vs the first timed P arm's image of the same gen, kernel-error scan of logs.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import resource
import shutil
import statistics as st
import subprocess
import sys
import time
import traceback
from pathlib import Path

MULTI = "https://repo.amd.com/rocm/whl-multi-arch/"
FAMILIES = {
    "klein": {"model": "unsloth/flux-3-image-klein", "steps": 16, "guidance": 1.0, "size": 1024},
    "krea": {"model": "unsloth/Krea-2-Turbo", "steps": 8, "guidance": 0.0, "size": 1024},
}
QVAE_REPO = "Qwen/Qwen-Image-2.1"
PROMPT = "a red fox sitting in a snowy pine forest at dawn, detailed fur, soft light"
ERR_RE = re.compile(r"hipError|HIP error|Memory access fault|Segmentation fault|segfault|core dumped|MIOpen\(HIP\): Error|"
                    r"illegal memory|HSA_STATUS_ERROR|Expected iter != ops_.end|RuntimeError|Traceback", re.I)
TORCH_FAMILY = re.compile(r"^(torch|torchvision|torchaudio|triton|pytorch-triton-rocm|rocm|rocm-sdk.*|amd-torch.*|"
                          r"amd-torchvision.*|amd-torchaudio.*|_rocm.*)$", re.I)


def _save(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent = 1, default = str), encoding = "utf-8")


# ---------------------------------------------------------------- arm side (runs in the venv under test)
def _scalar_status(s: dict) -> dict:
    return {k: v for k, v in (s or {}).items() if isinstance(v, (str, int, float, bool)) or v is None}


def arm_render(a, out: Path) -> None:
    obs: dict = {"arm": a.arm, "family": a.family, "pid": os.getpid()}
    try:
        backend = Path(a.checkout).resolve() / "studio" / "backend"
        sys.path.insert(0, str(backend))
        import torch

        from core.inference.diffusion import DiffusionBackend

        obs.update({"torch": torch.__version__, "hip": torch.version.hip, "device": torch.cuda.get_device_name(0),
                    "torch_file": torch.__file__, "tunableop_env": os.environ.get("UNSLOTH_DIFFUSION_ROCM_TUNABLEOP")})
        try:
            import triton
            obs["triton"] = triton.__version__
        except Exception as e:  # noqa: BLE001
            obs["triton"] = repr(e)
        fam = FAMILIES[a.family]
        eng = DiffusionBackend()
        t = time.time()
        eng.begin_load(fam["model"], local_files_only = False)
        while True:
            p = eng.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error":
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.time() - t > 3000:
                raise TimeoutError(f"load not ready: {p}")
            time.sleep(0.25)
        obs["load_s"] = round(time.time() - t, 2)
        obs["status"] = _scalar_status(eng.status())
        tr = eng._state.pipe.transformer
        ev_state = {"g": 0, "ev": {}}

        def pre(mod, args, kwargs = None):
            ev = torch.cuda.Event(enable_timing = True)
            ev.record()
            ev_state["ev"].setdefault(ev_state["g"], []).append(ev)

        hook = tr.register_forward_pre_hook(pre)
        gens = []
        for g in range(1, a.gens + 2):
            ev_state["g"] = g
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            res = eng.generate(prompt = PROMPT, width = fam["size"], height = fam["size"], steps = fam["steps"],
                               guidance = fam["guidance"], seed = 100 + g)
            torch.cuda.synchronize()
            wall = time.time() - t
            evs = ev_state["ev"].get(g, [])
            dts = [evs[i].elapsed_time(evs[i + 1]) for i in range(len(evs) - 1)]
            img = res["images"][0].convert("RGB")
            png = out.with_name(f"img_{a.arm}_g{g}.png")
            img.save(png)
            gens.append({"gen": g, "s_per_image": round(wall, 3), "calls": len(evs), "step_ms": [round(d, 2) for d in dts],
                         "steady_ms_from2": round(st.median(dts[2:]), 2) if len(dts) > 3 else None,
                         "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                         "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                         "pix_sha": hashlib.sha256(img.tobytes()).hexdigest(), "png": png.name})
            try:
                bg = getattr(eng._state, "bg_compile", None)
                gens[-1]["bg_pending_after"] = bool(bg is not None and bg.pending())
                gens[-1]["speed_deferred_after"] = bool(getattr(eng._state, "speed_deferred", False))
            except Exception as e:  # noqa: BLE001
                gens[-1]["bg_pending_after"] = repr(e)
            obs["gens"] = gens
            _save(out, obs)
        hook.remove()
        try:
            from core.inference import diffusion_rocm_tunableop as T
            obs["tunableop"] = {k: (sorted(v) if isinstance(v, set) else v) for k, v in T._STATE.items()
                                if k != "snapshot"}
        except Exception as e:  # noqa: BLE001
            obs["tunableop"] = repr(e)
        obs["status_after"] = _scalar_status(eng.status())
        obs["maxrss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
        obs["verdict"] = "ok"
    except BaseException as e:  # noqa: BLE001
        obs["verdict"] = "error"
        obs["error"] = repr(e)
        obs["traceback"] = traceback.format_exc()[-6000:]
    _save(out, obs)


def arm_qvae(a, out: Path) -> None:
    obs: dict = {"arm": a.arm, "family": "qvae", "pid": os.getpid()}
    try:
        import torch
        import diffusers
        from huggingface_hub import snapshot_download

        obs.update({"torch": torch.__version__, "hip": torch.version.hip, "diffusers": diffusers.__version__})
        d = snapshot_download(QVAE_REPO, allow_patterns = ["vae/*"], token = False)
        cfg = json.loads((Path(d) / "vae" / "config.json").read_text(encoding = "utf-8"))
        cls = getattr(diffusers, cfg["_class_name"])
        obs["vae_class"] = cls.__name__
        t = time.time()
        vae = cls.from_pretrained(d, subfolder = "vae", torch_dtype = torch.bfloat16).to("cuda")
        torch.cuda.synchronize()
        obs["load_s"] = round(time.time() - t, 2)
        gen = torch.Generator("cpu").manual_seed(0)
        hw = 1024 // int(cfg.get("scale_factor_spatial") or 8)
        z = torch.randn(1, int(cfg["z_dim"]), 1, hw, hw, generator = gen).to("cuda", torch.bfloat16)
        gens = []
        with torch.no_grad():
            for g in range(1, a.gens + 3):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t = time.time()
                x = vae.decode(z, return_dict = False)[0]
                torch.cuda.synchronize()
                wall = time.time() - t
                arr = ((x[0, :, 0].float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
                from PIL import Image
                png = out.with_name(f"img_{a.arm}_g{g}.png")
                Image.fromarray(arr).save(png)
                gens.append({"gen": g, "s_per_image": round(wall, 4),
                             "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                             "pix_sha": hashlib.sha256(arr.tobytes()).hexdigest(), "png": png.name})
                obs["gens"] = gens
                _save(out, obs)
        obs["maxrss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
        obs["verdict"] = "ok"
    except BaseException as e:  # noqa: BLE001
        obs["verdict"] = "error"
        obs["error"] = repr(e)
        obs["traceback"] = traceback.format_exc()[-6000:]
    _save(out, obs)


# ---------------------------------------------------------------- driver side (Studio venv python)
def _run(cmd, env = None, timeout = 1800, log = None) -> dict:
    t = time.time()
    try:
        p = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = timeout)
        rc, o = p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        rc, o = "timeout", str(e)
    if log:
        with open(log, "a", encoding = "utf-8") as f:
            f.write(f"$ {' '.join(map(str, cmd))}\n{o}\n=== rc {rc} ===\n")
    return {"cmd": " ".join(map(str, cmd))[:400], "rc": rc, "s": round(time.time() - t, 1), "tail": o[-3000:]}


def _uv() -> str | None:
    for c in [shutil.which("uv")] + glob.glob(os.path.expanduser("~/.local/bin/uv")) + \
             glob.glob(os.path.join(os.environ.get("UNSLOTH_STUDIO_HOME", "/nonexistent"), "**", "bin", "uv"),
                       recursive = True) + glob.glob(os.path.join(os.environ.get("RUNNER_TEMP", "/nonexistent"),
                                                                  "**", "bin", "uv"), recursive = True):
        if c and os.access(c, os.X_OK):
            return c
    return None


def _install_env() -> dict:
    env = dict(os.environ)
    for k in ("PIP_CONSTRAINT", "UV_CONSTRAINT", "PIP_EXTRA_INDEX_URL", "UV_EXTRA_INDEX_URL", "PIP_INDEX_URL",
              "UV_INDEX_URL", "UV_INDEX", "UV_DEFAULT_INDEX", "PYTHONPATH"):
        env.pop(k, None)
    env["PIP_CONFIG_FILE"] = os.devnull
    env["UV_NO_CONFIG"] = "1"
    return env


def _pkgs(py: str, uv: str | None, env: dict) -> list:
    cmd = [uv, "pip", "list", "--python", py, "--format", "json"] if uv else [py, "-m", "pip", "list", "--format", "json"]
    r = subprocess.run(cmd, env = env, capture_output = True, text = True)
    try:
        return json.loads(r.stdout)
    except Exception:  # noqa: BLE001
        return []


def _probe_torch(py: str) -> dict:
    code = ("import json, torch; d={'torch': torch.__version__, 'hip': torch.version.hip, 'file': torch.__file__, "
            "'gpu': torch.cuda.is_available() and torch.cuda.get_device_name(0), "
            "'arch': torch.cuda.is_available() and torch.cuda.get_device_properties(0).gcnArchName}\n"
            "try:\n import triton; d['triton']=triton.__version__\nexcept Exception as e: d['triton']=repr(e)\n"
            "x=torch.randn(512,512,device='cuda',dtype=torch.bfloat16); d['mm_ok']=bool(torch.isfinite(x@x).all())\n"
            "print('R714JSON'+json.dumps(d))")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    r = subprocess.run([py, "-c", code], capture_output = True, text = True, env = env, timeout = 600)
    for line in (r.stdout or "").splitlines():
        if line.startswith("R714JSON"):
            return json.loads(line[8:])
    return {"error": ((r.stdout or "") + (r.stderr or ""))[-2000:]}


def build_venv(tag: str, root: Path, log: Path) -> dict:
    src = Path(sys.prefix)
    dst = root / f"venv_{tag}"
    rec: dict = {"tag": tag, "src": str(src), "dst": str(dst), "steps": []}
    env = _install_env()
    uv = _uv()
    rec["uv"] = uv
    if dst.exists():
        shutil.rmtree(dst)
    t = time.time()
    rec["steps"].append(_run(["cp", "-a", str(src), str(dst)], log = log))
    rec["copy_s"] = round(time.time() - t, 1)
    py = str(dst / "bin" / "python")
    before = _pkgs(py, uv, env)
    fam = [p["name"] for p in before if TORCH_FAMILY.match(p["name"])]
    rec["removed"] = [f"{p['name']}=={p['version']}" for p in before if p["name"] in fam]
    if uv:
        rec["steps"].append(_run([uv, "pip", "uninstall", "--python", py] + fam, env = env, log = log))
    else:
        rec["steps"].append(_run([py, "-m", "pip", "uninstall", "-y"] + fam, env = env, log = log))
    specs = [f"torch[device-gfx1151]==2.11.0+{tag}", f"torchvision[device-gfx1151]==0.26.0+{tag}",
             f"torchaudio==2.11.0+{tag}"]
    if uv:
        cmd = [uv, "pip", "install", "--python", py, "--index-url", MULTI, "--extra-index-url",
               "https://pypi.org/simple"] + specs
    else:
        cmd = [py, "-m", "pip", "install", "--index-url", MULTI, "--extra-index-url", "https://pypi.org/simple"] + specs
    rec["steps"].append(_run(cmd, env = env, timeout = 2400, log = log))
    after = _pkgs(py, uv, env)
    bmap = {p["name"].lower(): p["version"] for p in before}
    amap = {p["name"].lower(): p["version"] for p in after}
    rec["diff"] = sorted(f"{k}: {bmap.get(k)} -> {amap.get(k)}" for k in set(bmap) | set(amap) if bmap.get(k) != amap.get(k))
    rec["torch"] = _probe_torch(py)
    rec["python"] = py
    rec["ok"] = bool(rec["torch"].get("torch", "").endswith(tag) and rec["torch"].get("mm_ok"))
    return rec


def _psnr(a, b) -> float | None:
    import numpy as np
    if a.shape != b.shape:
        return None
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return float("inf") if mse == 0 else round(10 * np.log10(255.0 ** 2 / mse), 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--arm-run", default = None, help = "internal: run one arm (family) in this interpreter")
    ap.add_argument("--arm", default = None)
    ap.add_argument("--family", default = "klein", choices = sorted(FAMILIES))
    ap.add_argument("--gens", type = int, default = 2)
    ap.add_argument("--tags", default = "rocm7.14.1,rocm7.14.0", help = "multi-arch wheel tags, one venv each")
    ap.add_argument("--order", default = "P,N1,N0,N0,N1,P,P,N1,N0", help = "timed arms; P = pin, Nk = k-th tag")
    ap.add_argument("--extra-order", default = "", help = "arm:variant, e.g. P:tunableoff,N1:tunableoff")
    ap.add_argument("--qvae-order", default = "", help = "Qwen-Image-2.1 VAE decode arms, e.g. P,N1,N1,P")
    ap.add_argument("--budget-min", type = float, default = 110)
    ap.add_argument("--arm-timeout", type = int, default = 2700)
    a = ap.parse_args()
    out = Path(a.out)
    if a.arm_run == "render":
        arm_render(a, out)
        return 0
    if a.arm_run == "qvae":
        arm_qvae(a, out)
        return 0
    t0 = time.time()
    obs: dict = {"state": a.state, "family": a.family, "fam": FAMILIES[a.family], "arms": [], "errors": [], "venvs": {}}
    if a.state != "head":
        obs["verdict"] = "ok"
        obs["note"] = "base runs nothing: one Studio tree, the variable is the wheel set (head state)"
        _save(out, obs)
        return 0
    root = Path(os.environ.get("RUNNER_TEMP") or out.parent) / "r714"
    root.mkdir(parents = True, exist_ok = True)
    work = out.parent / "r714_arms"
    work.mkdir(parents = True, exist_ok = True)
    os.environ["HF_HOME"] = str(root / "hf_home")
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    for k in ("CI", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        os.environ.pop(k, None)
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    tags = [t for t in a.tags.split(",") if t]
    pys = {"P": sys.executable}
    obs["venvs"]["P"] = {"tag": "pin", "python": sys.executable, "torch": _probe_torch(sys.executable),
                         "family_pkgs": [f"{p['name']}=={p['version']}" for p in _pkgs(sys.executable, _uv(), _install_env())
                                         if TORCH_FAMILY.match(p["name"])]}
    _save(out, obs)
    for i, tag in enumerate(tags):
        name = "N1" if tag.endswith("7.14.1") else "N0" if tag.endswith("7.14.0") else f"X{i}"
        rec = build_venv(tag, root, work / f"venv_{tag}.log")
        obs["venvs"][name] = rec
        _save(out, obs)
        if rec["ok"]:
            pys[name] = rec["python"]
        else:
            obs["errors"].append(f"venv {tag} not usable: {rec.get('torch')}")
    # predownload (not timed) the main family's public files once
    try:
        from huggingface_hub import snapshot_download
        t = time.time()
        snapshot_download(FAMILIES[a.family]["model"], token = False,
                          allow_patterns = ["*.json", "*.txt", "*.model", "transformer/*", "text_encoder/*", "vae/*",
                                            "tokenizer/*", "scheduler/*", "processor/*", "text_encoder_2/*",
                                            "tokenizer_2/*"])
        if a.qvae_order:
            snapshot_download(QVAE_REPO, allow_patterns = ["vae/*"], token = False)
        obs["download_s"] = round(time.time() - t, 1)
    except Exception as e:  # noqa: BLE001
        obs["errors"].append(f"download: {e!r}")
    _save(out, obs)

    def run_arm(idx: int, kind: str, name: str, variant: str, rnd: str) -> None:
        if name not in pys:
            obs["arms"].append({"i": idx, "arm": name, "variant": variant, "kind": kind, "round": rnd,
                                "verdict": "skipped", "error": "venv missing"})
            return
        label = f"a{idx:02d}_{kind}_{name}{'_' + variant if variant else ''}"
        ao = work / f"{label}.json"
        log = work / f"{label}.log"
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env.pop("UNSLOTH_DIFFUSION_ROCM_TUNABLEOP", None)
        if variant == "tunableoff":
            env["UNSLOTH_DIFFUSION_ROCM_TUNABLEOP"] = "0"
        cmd = [pys[name], os.path.abspath(__file__), "--state", a.state, "--checkout", a.checkout, "--out", str(ao),
               "--arm-run", kind, "--arm", label, "--family", a.family, "--gens", str(a.gens)]
        t = time.time()
        with open(log, "w", encoding = "utf-8") as lf:
            try:
                rc = subprocess.run(cmd, env = env, stdout = lf, stderr = subprocess.STDOUT,
                                    timeout = a.arm_timeout).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        rec = {"i": idx, "arm": name, "variant": variant, "kind": kind, "round": rnd, "rc": rc,
               "wall_s": round(time.time() - t, 1), "label": label}
        try:
            rec.update(json.loads(ao.read_text(encoding = "utf-8")))
            rec["arm"] = name  # the arm json's "arm" is the label
        except Exception as e:  # noqa: BLE001
            rec["verdict"] = "error"
            rec["error"] = f"no arm json: {e!r}"
        try:
            lines = log.read_text(encoding = "utf-8", errors = "replace").splitlines()
            rec["err_lines"] = [ln[:300] for ln in lines if ERR_RE.search(ln)][:30]
            rec["log_tail"] = lines[-30:]
        except Exception:  # noqa: BLE001
            pass
        obs["arms"].append(rec)
        _save(out, obs)

    idx = 0
    for name in ["P"] + [n for n in obs["venvs"] if n != "P"]:  # round 0: warm-up per venv
        run_arm(idx, "render", name, "", "warmup")
        idx += 1
    plan = [("render", n, "", "timed") for n in a.order.split(",") if n]
    plan += [("render",) + tuple(x.split(":", 1)) + ("extra",) for x in a.extra_order.split(",") if x]
    plan += [("qvae", n, "", "qvae") for n in a.qvae_order.split(",") if n]
    for kind, name, variant, rnd in plan:
        if (time.time() - t0) / 60 > a.budget_min:
            obs["errors"].append(f"budget: skipped {kind}:{name}:{variant} and later")
            break
        run_arm(idx, kind, name, variant, rnd)
        idx += 1
    # image identity vs the first timed pin arm (same gen index = same seed)
    try:
        import numpy as np
        from PIL import Image

        def ref_for(kind: str, rnd_ok) -> dict:
            for r in obs["arms"]:
                if r.get("kind") == kind and r["arm"] == "P" and rnd_ok(r) and r.get("verdict") == "ok":
                    return {g["gen"]: np.asarray(Image.open(work / g["png"]).convert("RGB")) for g in r.get("gens", [])}
            return {}

        refs = {"render": ref_for("render", lambda r: r["round"] == "timed"), "qvae": ref_for("qvae", lambda r: True)}
        for r in obs["arms"]:
            ref = refs.get(r.get("kind"), {})
            for g in r.get("gens") or []:
                if g["gen"] in ref:
                    g["psnr_vs_pin"] = _psnr(np.asarray(Image.open(work / g["png"]).convert("RGB")), ref[g["gen"]])
    except Exception as e:  # noqa: BLE001
        obs["errors"].append(f"psnr: {e!r}")
    timed = [r for r in obs["arms"] if r.get("round") in ("timed", "extra", "qvae")]
    obs["verdict"] = "ok" if timed and all(r.get("verdict") == "ok" for r in timed) else "incomplete"
    obs["total_min"] = round((time.time() - t0) / 60, 1)
    _save(out, obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
