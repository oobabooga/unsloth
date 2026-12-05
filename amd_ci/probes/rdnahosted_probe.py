#!/usr/bin/env python3
"""Probe (v2): explicit int8 with no compiled RDNA tier on gfx1151 Windows; the head reads the family's hosted int8
ConvRot DiT and runs it W8A8 on the eager RDNA Triton kernels, the base quantises the dense shards weight-only at load.
Load time, first image (load + first render) and steady s/image per arm. Observes only; judged by
criteria/rdnahosted_win.py. Every arm runs with RDNA_DIAG=1 (the hosted route's decisions printed to its log).

Both states:
  * decisions.py twice on the real GPU (Studio defaults; UNSLOTH_DIFFUSION_ROCM_COMPILE=0): RDNA tier reasons per
    family (rdna_eager_w8a8 is "absent" on a base tree), the pure-Triton kernel probe, the regional compile probe;
  * pytest: the new test file (absent on the base tree) and the tile race tests.
Head state only (its sibling ``base`` checkout ran first), after prefetching the base snapshot and the hosted int8
ConvRot file, one fresh process per arm (rdnaeager/arm.py), explicit int8 (bf16 text encoder), 1024^2:
  smoke  head, klein, COMPILE=0, 512^2, 2 steps, 1 render
  per family: W (throwaway, base), then B1 H1 H2 B2 with UNSLOTH_DIFFUSION_ROCM_COMPILE=0, HD1 head with
  UNSLOTH_ROCM_IMAGE_HOSTED_INT8=0 (must equal the base), klein HE1 head with speed_mode eager (compile allowed),
  R1 base at Studio defaults (compiled tier reference).
Then rdnaeager/score.py per family: LPIPS / PSNR / max-abs vs R1 and the listed pairs.

  python rdnaeager_probe.py --state head --checkout states/head --out obs_head.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from i8auto_probe import arm_env, fetch, pytest as run_pytest  # noqa: E402

TOOLS = HERE / "rdnaeager"
TESTS = ("tests/test_diffusion_rdna_eager_w8a8.py", "tests/test_diffusion_rdna_int8_tile_race.py")
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
INT8 = {"model_kind": "pipeline", "transformer_quant": "int8", "text_encoder_quant": "none"}
FAMILIES = {
    "klein": {"repo": "unsloth/flux-3-image-klein", "kind": "image", "ignore": ["*.png", "*.jpg", "variants/*"],
              "hosted": ("unsloth/flux-3-image-klein-FP8", "flux-3-image-klein-INT8-ConvRot.safetensors")},
    "q21": {"repo": "Qwen/Qwen-Image-2.1", "kind": "image", "ignore": ["*.png", "*.jpg", "*.webp", "assets/*"],
            "hosted": ("unsloth/Qwen-Image-2.1-FP8", "Qwen-Image-2.1-INT8-ConvRot.safetensors")},
}
DIAG = {"RDNA_DIAG": "1"}
NOCOMP = {"UNSLOTH_DIFFUSION_ROCM_COMPILE": "0", "RDNA_DIAG": "1"}
ENGAGE_KEYS = ("DIAG", "denoiser_prequant", "rocm_hosted", "hosted", "diffusion.speed", "transformer_quant", "W8A8", "rocm_compile", "regional compile", "deferred profile",
               "native_quant", "flux_convrot_fused", "speed_mode", "diffusion.loaded", "tile race", "RDNA")


def run_arm(tree: Path, fam: str, tag: str, load: dict, gen: dict, env_extra: dict, outdir: Path, hf_home: Path,
            prompts: int, warmup: int, same_seed: bool = False, timeout: int = 1500) -> dict:
    backend = tree / "studio" / "backend"
    spec = FAMILIES[fam]
    cmd = [sys.executable, "-u", str(TOOLS / "arm.py"), "--root", str(backend), "--kind", spec["kind"],
           "--model", spec["repo"], "--tag", f"{fam}_{tag}", "--out", str(outdir), "--load", json.dumps(load),
           "--gen", json.dumps(gen), "--prompts", str(prompts), "--warmup", str(warmup), "--tf", "none",
           "--prof-step", "-1", "--same-seed", "1" if same_seed else "0"]
    log = outdir / f"{fam}_{tag}.log"
    t0 = time.time()
    try:
        with open(log, "w", encoding = "utf-8") as fh:
            rc = subprocess.run(cmd, cwd = backend, stdout = fh, stderr = subprocess.STDOUT,
                                env = arm_env(hf_home, env_extra), timeout = timeout).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    try:
        rec = json.loads((outdir / f"{fam}_{tag}" / "record.json").read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        rec = {"verdict": "error", "error": f"no record: {exc}"[:300]}
    rec["rc"] = rc
    rec["arm_seconds"] = round(time.time() - t0, 1)
    rec["tree"] = tree.name
    rec["env_extra"] = env_extra
    rec["load_args"] = load
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    rec["log_tail"] = text[-3000:]
    rec["engage_lines"] = [x[:700] for x in text.splitlines() if any(k in x for k in ENGAGE_KEYS)][:300]
    for k in ("proc_load", "proc_end", "proc_dropped", "shapes", "i8_log"):
        rec.pop(k, None)
    return rec


def fetch_file(repo: str, filename: str, hf_home: Path, log: list) -> dict:
    code = ("import sys, time; from huggingface_hub import hf_hub_download\n"
            "t=time.time()\n"
            "for i in range(6):\n"
            "    try:\n"
            "        p=hf_hub_download(sys.argv[1], sys.argv[2], token=False); break\n"
            "    except Exception as e:\n"
            "        print('retry', i, repr(e)[:300], flush=True); time.sleep(20)\n"
            "else:\n"
            "    raise SystemExit(3)\n"
            "import os; print('FETCHED', p, os.path.getsize(p), round(time.time()-t,1), flush=True)\n")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-c", code, repo, filename], capture_output = True, text = True,
                       encoding = "utf-8", errors = "replace", env = arm_env(hf_home, {}), timeout = 7200)
    res = {"repo": repo, "file": filename, "rc": r.returncode, "seconds": round(time.time() - t0, 1),
           "tail": (r.stdout + r.stderr)[-1500:]}
    log.append(res)
    return res


def decisions(checkout: Path, out: Path, tag: str, env_extra: dict) -> dict:
    backend = checkout / "studio" / "backend"
    dest = out.with_name(f"{out.stem}.decisions_{tag}.json")
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-u", str(TOOLS / "decisions.py"), "--root", str(backend), "--out",
                            str(dest)], cwd = backend, capture_output = True, text = True, encoding = "utf-8",
                           errors = "replace", env = arm_env(out.parent / "hf_unused", env_extra), timeout = 1800)
        rc, tail = r.returncode, (r.stdout + r.stderr)[-3000:]
    except subprocess.TimeoutExpired:
        rc, tail = "timeout", ""
    try:
        res = json.loads(dest.read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        res = {"error": f"no decisions: {exc}"[:300]}
    res["rc"], res["tail"], res["seconds"] = rc, tail, round(time.time() - t0, 1)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--families", default = "klein,q21")
    ap.add_argument("--prompts", type = int, default = 3)
    ap.add_argument("--klein-steps", type = int, default = 8)
    ap.add_argument("--q21-steps", type = int, default = 6)
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    checkout = Path(a.checkout).resolve()
    obs: dict = {"state": a.state, "python": sys.executable, "checkout": str(checkout), "platform": sys.platform,
                 "args": vars(a)}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        import torch
        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        obs["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if obs["gpu"] else None
        import triton
        obs["triton"] = triton.__version__
    except Exception as exc:  # noqa: BLE001
        obs["env_error"] = repr(exc)[:500]
    try:
        obs["rev"] = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output = True,
                                    text = True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    obs["decisions"] = decisions(checkout, out, "default", {})
    save()
    obs["decisions_nocompile"] = decisions(checkout, out, "nocompile", NOCOMP)
    save()
    import i8auto_probe
    i8auto_probe.TESTS = TESTS
    obs["pytest"] = run_pytest(checkout, sys.executable, out)
    save()
    if a.state != "head":
        return 0
    trees = {"base": checkout.parent / "base", "head": checkout}
    if not (trees["base"] / "studio").is_dir():
        obs["driver_error"] = f"no base checkout at {trees['base']}"
        save()
        return 0
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "rdnaeager_work"
    work.mkdir(parents = True, exist_ok = True)
    hf_home = work / "hf"
    arms_dir = out.parent / "rdnaeager_arms"
    arms_dir.mkdir(parents = True, exist_ok = True)
    obs["lpips_install"] = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-deps", "lpips"],
        capture_output = True, text = True).returncode
    obs["fetch"], obs["arms"], obs["scores"] = [], {}, {}

    def arm(fam, tag, tree, load, gen, env, prompts, warmup, same_seed = False):
        rec = run_arm(trees[tree], fam, tag, load, gen, env, arms_dir, hf_home, prompts, warmup, same_seed)
        rec.update(side = tag.rstrip("0123456789ab"), family = fam)
        obs["arms"][f"{fam}_{tag}"] = rec
        save()
        return rec

    def score(fam, pairs):
        t0 = time.time()
        try:
            sc = subprocess.run([sys.executable, "-u", str(TOOLS / "score.py"), "--out", str(arms_dir), "--family",
                                 fam, "--ref", "R1", "--pairs", pairs, "--kind", "image"],
                                capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                                env = arm_env(hf_home, {}), timeout = 3600)
            obs.setdefault("score_rc", {})[fam] = sc.returncode
            obs.setdefault("score_tail", {})[fam] = (sc.stdout + sc.stderr)[-2000:]
        except subprocess.TimeoutExpired:
            obs.setdefault("score_rc", {})[fam] = "timeout"
        try:
            obs["scores"][fam] = json.loads((arms_dir / f"scores_{fam}.json").read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            obs["scores"][fam] = {"error": repr(exc)[:300], "seconds": round(time.time() - t0, 1)}
        save()

    fams = [f for f in a.families.split(",") if f]
    for fam in fams:
        spec = FAMILIES[fam]
        got = fetch(spec["repo"], spec["ignore"], hf_home, obs["fetch"])
        hosted = fetch_file(*spec["hosted"], hf_home, obs["fetch"])
        save()
        if got["rc"] != 0 or hosted["rc"] != 0:
            obs.setdefault("driver_errors", []).append(f"{fam}: fetch failed")
            save()
            continue
        steps = a.klein_steps if fam == "klein" else a.q21_steps
        gen = {"width": 1024, "height": 1024, "steps": steps}
        if fam == "klein":
            # smoke first: a broken environment stops here, not after an hour of arms
            sm = arm(fam, "S1", "head", INT8, {"width": 512, "height": 512, "steps": 2}, NOCOMP, 1, 0)
            engaged = sum(r.get("rdna_eager_mm_calls") or 0 for r in sm.get("renders") or [])
            obs["smoke"] = {"verdict": sm.get("verdict"), "rdna_eager_mm_calls": engaged,
                            "w8a8_layers": sm.get("w8a8_layers")}
            save()
            if sm.get("verdict") != "ok":
                obs.setdefault("driver_errors", []).append("smoke arm failed: stopping")
                save()
                return 0
        arm(fam, "W", "base", INT8, gen, NOCOMP, 0, 1)
        for tag, tree in (("B1", "base"), ("H1", "head"), ("H2", "head"), ("B2", "base")):
            arm(fam, tag, tree, INT8, gen, NOCOMP, a.prompts, 1)
        # head without the hosted file: must be the base's weight-only build (no W8A8 quantise at load)
        arm(fam, "HD1", "head", INT8, gen, dict(NOCOMP, UNSLOTH_ROCM_IMAGE_HOSTED_INT8 = "0"), a.prompts, 1)
        pairs = "H1:B1,B2:B1,H2:H1,H2:B2,H1:R1,B1:R1,HD1:B1"
        if fam == "klein":
            arm(fam, "HE1", "head", dict(INT8, speed_mode = "eager"), gen, DIAG, a.prompts, 1)
            pairs += ",HE1:H1,HE1:R1"
        arm(fam, "R1", "base", INT8, gen, DIAG, a.prompts, 2)
        score(fam, pairs)
        shutil.rmtree(hf_home / "hub", ignore_errors = True)
        save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
