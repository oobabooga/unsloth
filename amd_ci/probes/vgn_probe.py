#!/usr/bin/env python3
"""Probe: ROCm GroupNorm + SiLU VAE pass (ledger I-30f287ca) and the VAE attention softmax share (I-db81e346) on
gfx1151. Observes only; criteria judge. Runs from the head step (both trees are on disk there: <checkout>/../base),
every arm a fresh process importing its own tree. No token is read or passed. Items (comma list):
  cdec_<m>   correctness: base arm, head arm, fp32 reference; engagement, finite, max abs / PSNR (shared GPU is fine)
  sdec_<m>   decode timing: base / head arms interleaved B H H B ..., ROUNDS + 1 pairs (base repeats = A/A floor)
  soft_<m>   softmax share + bitwise plain-vs-safe softmax (base tree)
  e2e_klein  Studio full render, arms B H H B B H (fresh process each: load + warm-up + timed renders)
  e2esmoke_klein  the same wiring with one base and one head arm (shared GPU smoke)
  python vgn_probe.py --state head --checkout <tree> --out obs.json --items cdec_klein,cdec_zimage,soft_klein
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent / "vgn"
SECRET_ENVS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "WANDB_API_KEY")
ROUNDS = 3


def child_env():
    env = {k: v for k, v in os.environ.items() if k not in SECRET_ENVS and not k.startswith("GH_TOKEN")}
    if env.get("RUNNER_TEMP") and not env.get("HF_HOME"):
        env["HF_HOME"] = os.path.join(env["RUNNER_TEMP"], "hf_home")
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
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


def cmp(a, b) -> dict:
    import torch
    a, b = a.float(), b.float()
    mse = (a - b).pow(2).mean().item()
    # decoder output is in [-1, 1]: peak-to-peak 2
    return {"max_abs": (a - b).abs().max().item(), "psnr": float("inf") if mse == 0 else
            10 * torch.log10(torch.tensor(4.0 / mse)).item()}


def prep(model, ctx, obs):
    o = ctx["work"] / f"prep_{model}.json"
    if not (ctx["work"] / f"latent_{model}_1024.pt").is_file():
        obs.setdefault("prep", {})[model] = run([HERE / "decode.py", "--model", model, "--arm", "prep", "--backend",
                                                 ctx["head"], "--work", ctx["work"], "--out", o], o, ctx["log"], 2400)
    return (ctx["work"] / f"latent_{model}_1024.pt").is_file()


def dec_arm(model, arm, tree, tag, ctx, res):
    o = ctx["work"] / f"dec_{model}_{tag}.json"
    r = run([HERE / "decode.py", "--model", model, "--arm", arm, "--backend", ctx.get(tree, ctx["head"]), "--work",
             ctx["work"], "--out", o, "--tag", tag], o, ctx["log"], 2400)
    r.update({"tag": tag, "tree": tree})
    res["arms"].append(r)
    return r


def item_cdec(model, ctx, obs):
    res = obs.setdefault(f"cdec_{model}", {"arms": []})
    if not prep(model, ctx, obs):
        res["error"] = "prep failed"
        return
    dec_arm(model, "fp32", "head", "fp32", ctx, res)
    dec_arm(model, "studio", "base", "base", ctx, res)
    dec_arm(model, "studio", "head", "head", ctx, res)
    import torch
    t = {n: ctx["work"] / f"dec_{model}_{a}_{n}.pt" for n, a in (("fp32", "fp32"), ("base", "studio"),
                                                                  ("head", "studio"))}
    if all(p.is_file() for p in t.values()):
        x = {n: torch.load(p) for n, p in t.items()}
        res["cmp"] = {"head_vs_base": cmp(x["head"], x["base"]), "head_vs_fp32": cmp(x["head"], x["fp32"]),
                      "base_vs_fp32": cmp(x["base"], x["fp32"])}
    for p in t.values():
        p.unlink(missing_ok = True)


def item_sdec(model, ctx, obs):
    res = obs.setdefault(f"sdec_{model}", {"arms": []})
    if not prep(model, ctx, obs):
        res["error"] = "prep failed"
        return
    for rnd in range(ROUNDS + 1):
        for tree in (("base", "head") if rnd % 2 == 0 else ("head", "base")):
            dec_arm(model, "studio", tree, f"{tree}_r{rnd}", ctx, res)
    for p in ctx["work"].glob(f"dec_{model}_studio_*.pt"):
        p.unlink()


def item_soft(model, ctx, obs):
    if not prep(model, ctx, obs):
        obs[f"soft_{model}"] = {"error": "prep failed"}
        return
    o = ctx["work"] / f"soft_{model}.json"
    obs[f"soft_{model}"] = run([HERE / "soft.py", "--model", model, "--backend", ctx["base"], "--work", ctx["work"],
                                "--out", o], o, ctx["log"], 2400)


def item_e2e(ctx, obs, gens, key = "e2e_klein", order = ("base", "head", "head", "base", "base", "head")):
    res = obs.setdefault(key, {"arms": []})
    for i, tree in enumerate(order):
        tag = f"{tree}_a{i}"
        o = ctx["work"] / f"e2e_{tag}.json"
        r = run([HERE / "render.py", "--backend", ctx[tree], "--out", o, "--tag", tag, "--gens", str(gens)], o,
                ctx["log"], 3600)
        r.update({"tree": tree, "arm_index": i})
        res["arms"].append(r)
        save_obs(ctx, obs)
    try:
        import numpy as np
        from PIL import Image
        first = {}
        for r in res["arms"]:
            for g in r.get("gens") or []:
                p = ctx["work"] / g["png"]
                if p.is_file():
                    first.setdefault((r["tree"], g["gen"]), p)
        psnr = {}
        for (tree, g), p in first.items():
            if tree == "head" and ("base", g) in first:
                a = np.asarray(Image.open(p), dtype = np.float64)
                b = np.asarray(Image.open(first[("base", g)]), dtype = np.float64)
                mse = ((a - b) ** 2).mean()
                psnr[str(g)] = float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))
        res["img_psnr_head_vs_base"] = psnr
    except Exception as exc:  # noqa: BLE001
        res["psnr_error"] = repr(exc)


def save_obs(ctx, obs):
    ctx["out"].write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--items", default = "cdec_klein,cdec_zimage,soft_klein,soft_q21")
    ap.add_argument("--gens", type = int, default = 3)
    a = ap.parse_args()
    out = Path(a.out)
    obs: dict = {"state": a.state, "args": {"items": a.items, "gens": a.gens}}
    if a.state != "head":
        obs["skipped"] = "measured from the head step only"
        out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
        return 0
    head = Path(a.checkout).resolve()
    ctx = {"base": str(head.parent / "base" / "studio" / "backend"), "head": str(head / "studio" / "backend"),
           "work": out.parent / "vgnwork", "log": out.parent / "vgn_children.log", "out": out}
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
    obs["head_has_gn_pass"] = "group_norm_act_nchw" in (Path(ctx["head"]) / "core/inference/diffusion_vae_fused.py"
                                                         ).read_text(encoding = "utf-8")
    obs["base_has_gn_pass"] = "group_norm_act_nchw" in (Path(ctx["base"]) / "core/inference/diffusion_vae_fused.py"
                                                         ).read_text(encoding = "utf-8")
    save_obs(ctx, obs)
    for item in a.items.split(","):
        t = time.time()
        try:
            if item.startswith("cdec_"):
                item_cdec(item[5:], ctx, obs)
            elif item.startswith("sdec_"):
                item_sdec(item[5:], ctx, obs)
            elif item.startswith("soft_"):
                item_soft(item[5:], ctx, obs)
            elif item == "e2e_klein":
                item_e2e(ctx, obs, a.gens)
            elif item == "e2esmoke_klein":  # wiring only (shared GPU): one base and one head arm, one timed render
                item_e2e(ctx, obs, 1, item, ("base", "head"))
            else:
                obs[f"{item}_error"] = "unknown item"
        except Exception:  # noqa: BLE001
            import traceback
            obs[f"{item}_error"] = traceback.format_exc()[-2000:]
        obs.setdefault("item_s", {})[item] = round(time.time() - t, 1)
        save_obs(ctx, obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
