#!/usr/bin/env python3
"""Probe: Wan2.2-TI2V-5B fused block on ROCm (observes only; criteria/wln_measure.py). Runs in the head step: base
tree vs head tree, every arm a fresh process, ABAB/BABA rounds (base A/A = noise), one fp32 stock reference, and a
head-tree per-block micro. No token is read or passed.

  python wln_probe.py --state head --checkout <tree> --out obs.json [--items micro,steps]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent / "wln"
SECRET_ENVS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "WANDB_API_KEY")
ROUNDS = 3


def child_env():
    env = {k: v for k, v in os.environ.items() if k not in SECRET_ENVS and not k.startswith("GH_TOKEN")}
    if env.get("RUNNER_TEMP") and not env.get("HF_HOME"):
        env["HF_HOME"] = os.path.join(env["RUNNER_TEMP"], "hf_home")
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = env.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    return env


def run(args, out: Path, log: Path, timeout = 3600) -> dict:
    t = time.time()
    with open(log, "ab") as fh:
        fh.write(f"\n=== {' '.join(map(str, args))}\n".encode())
        fh.flush()
        try:
            rc = subprocess.run([sys.executable, *map(str, args)], stdout = fh, stderr = subprocess.STDOUT,
                                env = child_env(), timeout = timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    res = {"rc": rc, "wall_s": round(time.time() - t, 1)}
    if out.is_file():
        try:
            res.update(json.loads(out.read_text(encoding = "utf-8")))
        except Exception as exc:  # noqa: BLE001
            res["parse_error"] = repr(exc)
    else:
        res["missing"] = True
    return res


def stats(a, b) -> dict:
    import torch
    a, b = a.float(), b.float()
    mse = (a - b).pow(2).mean().item()
    peak = max(b.abs().max().item(), 1e-12)
    return {"psnr": float("inf") if mse == 0 else 10 * math.log10(peak * peak / mse),
            "max_abs": (a - b).abs().max().item(), "equal": bool(torch.equal(a, b))}


def item_micro(ctx, obs):
    o = ctx["work"] / "micro.json"
    obs["micro"] = run([HERE / "step.py", "--arm", "micro", "--backend", ctx["head"], "--work", ctx["work"],
                        "--out", o, "--tag", "micro"], o, ctx["log"], timeout = 2400)


def item_steps(ctx, obs):
    work, log = ctx["work"], ctx["log"]
    res = obs.setdefault("steps", {"arms": []})
    o = work / "prep.json"
    res["prep"] = run([HERE / "step.py", "--arm", "prep", "--backend", ctx["head"], "--work", work, "--out", o], o,
                      log, timeout = 3600)
    if res["prep"].get("error") or res["prep"].get("rc") != 0:
        return
    o = work / "fp32.json"
    res["fp32"] = run([HERE / "step.py", "--arm", "fp32", "--backend", ctx["base"], "--work", work, "--out", o,
                       "--tag", "fp32"], o, log, timeout = 3600)
    for rnd in range(ROUNDS):
        for name in (("base", "head") if rnd % 2 == 0 else ("head", "base")):
            tag = f"{name}_r{rnd}"
            o = work / f"{tag}.json"
            r = run([HERE / "step.py", "--arm", "studio", "--backend", ctx[name], "--work", work, "--out", o,
                     "--tag", tag], o, log, timeout = 3600)
            r.update({"tree": name, "round": rnd})
            res["arms"].append(r)
            obs["_save"]()
    import torch
    cmp: dict = {}
    for p in sorted(work.glob("*_s*.pt")):
        tag, shape = p.stem.rsplit("_", 1)
        if tag == "fp32":
            continue
        t = torch.load(p)
        c = cmp.setdefault(shape, {})
        ref = work / f"fp32_{shape}.pt"
        b0 = work / f"base_r0_{shape}.pt"
        c[tag] = {"vs_fp32": stats(t, torch.load(ref)) if ref.is_file() else None,
                  "vs_base_r0": stats(t, torch.load(b0)) if b0.is_file() else None}
    res["parity"] = cmp


def item_render(ctx, obs):
    work, log = ctx["work"], ctx["log"]
    res = obs.setdefault("render", {"arms": []})
    o = work / "prep_full.json"
    res["prep"] = run([HERE / "step.py", "--arm", "prep_full", "--backend", ctx["head"], "--work", work, "--out", o],
                      o, log, timeout = 3600)
    if res["prep"].get("error") or res["prep"].get("rc") != 0:
        return
    for rnd in range(ROUNDS):
        for name in (("base", "head") if rnd % 2 == 0 else ("head", "base")):
            tag = f"{name}_r{rnd}"
            o = work / f"render_{tag}.json"
            r = run([HERE / "render.py", "--backend", ctx[name], "--work", work, "--out", o, "--tag", tag,
                     "--speed", "eager"], o, log, timeout = 3600)
            r.update({"tree": name, "round": rnd})
            res["arms"].append(r)
            obs["_save"]()
    # Studio's default tier once per tree (engagement only: a compiled block traces stock by design)
    for name in ("base", "head"):
        tag = f"{name}_default"
        o = work / f"render_{tag}.json"
        r = run([HERE / "render.py", "--backend", ctx[name], "--work", work, "--out", o, "--tag", tag,
                 "--speed", "default"], o, log, timeout = 3600)
        r.update({"tree": name, "round": "default"})
        res["arms"].append(r)
        obs["_save"]()
    import numpy as np
    par: dict = {}
    ref = work / "render_base_r0_1.npy"
    if ref.is_file():
        b = np.load(ref).astype(np.float64)
        for p in sorted(work.glob("render_*_1.npy")):
            t = np.load(p).astype(np.float64)
            if t.shape != b.shape:
                par[p.stem] = {"shape": list(t.shape)}
                continue
            mse = float(((t - b) ** 2).mean())
            par[p.stem] = {"equal": bool((t == b).all()), "max_abs": float(np.abs(t - b).max()),
                           "psnr_255": float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)}
    res["parity_vs_base_r0"] = par


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--items", default = "micro,steps")
    a = ap.parse_args()
    out = Path(a.out)
    obs: dict = {"state": a.state, "args": {"items": a.items}}

    def save():
        out.write_text(json.dumps({k: v for k, v in obs.items() if k != "_save"}, indent = 1, default = str),
                       encoding = "utf-8")
    obs["_save"] = save
    if a.state != "head":
        obs["skipped"] = "measured from the head step only"
        save()
        return 0
    head = Path(a.checkout).resolve()
    ctx = {"base": str(head.parent / "base" / "studio" / "backend"), "head": str(head / "studio" / "backend"),
           "work": out.parent / "wlnwork", "log": out.parent / "wln_children.log"}
    ctx["work"].mkdir(parents = True, exist_ok = True)
    try:
        import torch
        import triton
        obs["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                      "python": sys.version.split()[0], "platform": sys.platform}
    except Exception as exc:  # noqa: BLE001
        obs["env_error"] = repr(exc)
    obs["trees_exist"] = {k: Path(ctx[k]).is_dir() for k in ("base", "head")}
    save()
    for item in a.items.split(","):
        t = time.time()
        try:
            {"micro": item_micro, "steps": item_steps, "render": item_render}[item](ctx, obs)
        except Exception:  # noqa: BLE001
            import traceback
            obs[f"{item}_error"] = traceback.format_exc()[-2000:]
        obs.setdefault("item_s", {})[item] = round(time.time() - t, 1)
        save()
    for p in ctx["work"].glob("*.pt"):
        p.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
