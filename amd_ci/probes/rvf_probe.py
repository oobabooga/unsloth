#!/usr/bin/env python3
"""Probe: ROCm fused VAE norm (+SiLU) candidates on gfx1151 (observes only; criteria/rvf_measure.py judges no
difference between states). Runs on the head state only. Micro: one process per kind. Decode: every arm a fresh
process, stock / fused ABBA x3 rounds (stock A/A = noise), plus one fp32 stock reference. No token is read or passed.

  python rvf_probe.py --state head --checkout <tree> --out obs.json [--items micro_rms,micro_gn,dec_q21,dec_qwen,dec_zimage]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent / "rvf"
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


def psnr(a, b) -> float:
    import torch
    mse = (a.float() - b.float()).pow(2).mean().item()
    return float("inf") if mse == 0 else 10 * torch.log10(torch.tensor(4.0 / mse)).item()


def item_micro(kind, ctx, obs):
    o = ctx["work"] / f"micro_{kind}.json"
    obs[f"micro_{kind}"] = run([HERE / "micro.py", "--kind", kind, "--backend", ctx["head"], "--out", o], o,
                               ctx["log"], timeout = 3600)


def item_dec(model, ctx, obs):
    work, log = ctx["work"], ctx["log"]
    key = f"dec_{model}"
    res = obs.setdefault(key, {"arms": []})

    def arm(name, tag):
        o = work / f"{key}_{name}_{tag}.json"
        r = run([HERE / "decode.py", "--model", model, "--arm", name, "--backend", ctx["head"], "--work", work,
                 "--out", o, "--tag", tag], o, log, timeout = 2400)
        r["tag"] = tag
        res["arms"].append(r)
        return r
    prep = arm("prep", "p")
    if prep.get("error") or prep.get("rc") != 0:
        return
    arm("fp32", "ref")
    for rnd in range(ROUNDS):
        for name in (("stock", "fused") if rnd % 2 == 0 else ("fused", "stock")):
            arm(name, f"r{rnd}")
    import torch
    files = {p.stem: p for p in work.glob(f"dec_{model}_*.pt")}
    ref = files.get(f"dec_{model}_fp32_ref")
    s0 = files.get(f"dec_{model}_stock_r0")
    cmp = {}
    for stem, p in sorted(files.items()):
        t = torch.load(p)
        cmp[stem] = {"vs_fp32": psnr(t, torch.load(ref)) if ref else None,
                     "vs_stock_r0": psnr(t, torch.load(s0)) if s0 else None}
    res["psnr"] = cmp
    for p in files.values():
        p.unlink()


def item_sdec(model, ctx, obs):
    """Studio's own VAE speed steps, base tree vs head tree, fresh process per arm, ABBA x3 (+ one more base pair)."""
    work, log = ctx["work"], ctx["log"]
    key = f"sdec_{model}"
    res = obs.setdefault(key, {"arms": []})

    def arm(name, tree, tag):
        o = work / f"{key}_{name}_{tag}.json"
        r = run([HERE / "decode.py", "--model", model, "--arm", "studio", "--backend", tree, "--work", work,
                 "--out", o, "--tag", f"{name}_{tag}"], o, log, timeout = 2400)
        r.update({"tag": tag, "tree": name})
        res["arms"].append(r)
        return r
    o = work / f"{key}_prep.json"
    prep = run([HERE / "decode.py", "--model", model, "--arm", "prep", "--backend", ctx["head"], "--work", work,
                "--out", o], o, log, timeout = 2400)
    res["prep"] = prep
    if prep.get("error") or prep.get("rc") != 0:
        return
    for rnd in range(ROUNDS + 1):
        for name in (("base", "head") if rnd % 2 == 0 else ("head", "base")):
            arm(name, ctx[name], f"r{rnd}")
    import torch
    files = {p.stem: p for p in work.glob(f"dec_{model}_studio_*.pt")}
    b0 = files.get(f"dec_{model}_studio_base_r0")
    res["psnr_vs_base_r0"] = {k: psnr(torch.load(p), torch.load(b0)) for k, p in sorted(files.items())} if b0 else {}
    for p in files.values():
        p.unlink()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--items", default = "micro_rms,micro_gn,dec_q21,dec_qwen,dec_zimage")
    a = ap.parse_args()
    out = Path(a.out)
    obs: dict = {"state": a.state, "args": {"items": a.items}}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    if a.state != "head":
        obs["skipped"] = "measured from the head step only"
        save()
        return 0
    head = Path(a.checkout).resolve()
    ctx = {"base": str(head.parent / "base" / "studio" / "backend"), "head": str(head / "studio" / "backend"), "work": out.parent / "rvfwork", "log": out.parent / "rvf_children.log"}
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
            if item.startswith("micro_"):
                item_micro(item[6:], ctx, obs)
            elif item.startswith("sdec_"):
                item_sdec(item[5:], ctx, obs)
            elif item.startswith("dec_"):
                item_dec(item[4:], ctx, obs)
            else:
                obs[f"{item}_error"] = "unknown item"
        except Exception:  # noqa: BLE001
            import traceback
            obs[f"{item}_error"] = traceback.format_exc()[-2000:]
        obs.setdefault("item_s", {})[item] = round(time.time() - t, 1)
        save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
