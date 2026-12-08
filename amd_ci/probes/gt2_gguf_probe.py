#!/usr/bin/env python3
"""GT2 G948 probe: does unsloth main LoRA-train unsloth GGUF files (gguf_packed) here, and does the Studio GGUF
journey work. Observes only (criteria/gt2_gguf_matrix.py reports). Runs at `head` only (= unsloth main plus an
inert marker file); any other state writes a `_skipped` record at once.

--mode core   : gt2/gguf_matrix.py --install (zoo main) over --models; a model whose load died in the known
                block_swap head_dim bug (zoo #3452) is rerun with --zoo-pr-url/--zoo-pr-ref.
--mode studio : gt2/studio_probe.py gguf cell on gemma-4-E2B UD-IQ2_M through the job's own Studio install
                (install.sh / install.ps1 --local of the head tree); rerun after a --no-deps overlay of the PR zoo
                when it hits the same bug.
JSON goes to --out only.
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

HERE = Path(__file__).resolve().parent / "gt2"
BUG = ("AmbiguousGlobalPerLayerAttributeError", "estimate_training_reserve_bytes")


def run(cmd, log, env = None, cwd = None, timeout = 6 * 3600):
    t = time.time()
    with open(log, "ab") as fh:
        fh.write(("\n+ " + " ".join(map(str, cmd)) + "\n").encode())
        fh.flush()
        try:
            rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, cwd = cwd, timeout = timeout).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    return rc, round(time.time() - t, 1)


def hits_bug(blob) -> bool:
    s = json.dumps(blob, default = str)
    return any(b in s for b in BUG)


def zoo_version(py):
    r = subprocess.run([py, "-c", "import importlib.metadata as m;print(m.version('unsloth_zoo'))"], capture_output = True, text = True)
    d = subprocess.run([py, "-c", "import importlib.metadata as m,sys;print(m.distribution('unsloth_zoo').read_text('direct_url.json') or '')"],
                       capture_output = True, text = True)
    return {"version": r.stdout.strip() or r.stderr[-300:], "direct_url": d.stdout.strip()[:300]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--mode", choices = ("core", "studio"), required = True)
    ap.add_argument("--models", default = "e2b,gemma26,qwen38,inkling,qwen4")
    ap.add_argument("--steps", type = int, default = 20)
    ap.add_argument("--cell-timeout", type = int, default = 3600)
    ap.add_argument("--transformers", default = None, help = "core: upgrade transformers to this after the install")
    ap.add_argument("--online", action = "store_true", help = "GT2_CELL_ONLINE=1: cells load without local_files_only")
    ap.add_argument("--zoo-pr-url", default = "https://github.com/aidxhxr/unsloth-zoo")
    ap.add_argument("--zoo-pr-ref", default = "09d927d74efaebec22acadbb257e4b48f7070bf8")
    args = ap.parse_args()
    out = args.out.resolve()
    obs: dict = {"state": args.state, "mode": args.mode, "platform": sys.platform, "python": sys.executable}

    def dump():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    if args.state != "head":
        obs["_skipped"] = ["GGUF matrix (head only: this observes unsloth main, not a change)"]
        dump()
        return 0
    art = out.parent / f"gt2_{args.mode}"  # uploaded (json + logs only)
    art.mkdir(parents = True, exist_ok = True)
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent.parent).resolve() / f"gt2w_{args.mode}"
    work.mkdir(parents = True, exist_ok = True)
    py = sys.executable
    env = dict(os.environ, PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1")
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(k, None)
    if args.online:
        env["GT2_CELL_ONLINE"] = "1"
    obs["online"] = args.online
    obs["zoo_before"] = zoo_version(py)
    if args.mode == "core":
        obs["runs"] = {}
        obs["transformers_override"] = args.transformers
        plan = [("zoo_main", "https://github.com/unslothai/unsloth-zoo", "main", args.models)]
        i = 0
        while i < len(plan):
            tag, url, ref, models = plan[i]
            i += 1
            o = art / tag
            o.mkdir(exist_ok = True)
            e = dict(env, GT2_OUT = str(o), HF_HOME = str(work / "hf_home"))
            cmd = [py, "-u", str(HERE / "gguf_matrix.py"), "--models", models, "--install", "--zoo-url", url, "--zoo-ref", ref,
                   "--steps", str(args.steps), "--cell", str(HERE / "gguf_cell.py"), "--cell-timeout", str(args.cell_timeout),
                   "--models-dir", str(work / "models")]
            if args.transformers:
                cmd += ["--transformers", args.transformers]
            rc, dt = run(cmd, art / f"{tag}_driver.log", env = e, cwd = str(work))
            try:
                summ = json.loads((o / "summary.json").read_text(encoding = "utf-8"))
            except Exception as ex:  # noqa: BLE001
                summ = {"error": repr(ex)}
            obs["runs"][tag] = {"rc": rc, "s": dt, "zoo": f"{url}@{ref}", "summary": summ, "zoo_installed": zoo_version(py)}
            dump()
            if tag == "zoo_main":
                bad = [c["model"] for c in summ.get("cells") or [] if hits_bug(c)]
                obs["bug_hit_on_main"] = bad
                if bad:
                    plan.append(("zoo_pr3452", args.zoo_pr_url, args.zoo_pr_ref, ",".join(bad)))
        # drop bulky dirs from the uploaded tree (trainer_out, LoRA GGUF exports): keep json + logs + sizes
        for p in list(art.rglob("*")):
            if p.is_dir() and (p.name == "trainer_out" or p.name.startswith("lora_gguf_")):
                shutil.rmtree(p, ignore_errors = True)
    else:
        senv = dict(env, UNSLOTH_STUDIO_MAX_EXCEPTION_CHARS = "60000", GT2_GGUF_REPO = "unsloth/gemma-4-E2B-it-GGUF", GT2_GGUF_QUANT = "UD-IQ2_M")
        obs["studio_home"] = os.environ.get("UNSLOTH_STUDIO_HOME")
        obs["runs"] = {}
        for tag in ("zoo_installed", "zoo_pr3452"):
            if tag == "zoo_pr3452":
                if not hits_bug(obs["runs"]["zoo_installed"]):
                    break
                uv = shutil.which("uv")
                z = f"unsloth_zoo @ git+{args.zoo_pr_url}@{args.zoo_pr_ref}"
                cmd = ([uv, "pip", "install", "--python", py] if uv else [py, "-m", "pip", "install"]) + ["--no-deps", "--force-reinstall", z]
                obs["overlay_rc"] = run(cmd, art / "overlay.log", env = env)[0]
            sub = art / tag
            sub.mkdir(exist_ok = True)
            res = sub / "studio_obs.json"
            cmd = [py, "-u", str(HERE / "studio_probe.py"), "--state", "head", "--checkout", args.checkout, "--out", str(res),
                   "--cells", "gguf", "--steps", str(args.steps), "--no-ui"]
            rc, dt = run(cmd, sub / "studio_probe.log", env = senv, cwd = str(work))
            try:
                so = json.loads(res.read_text(encoding = "utf-8"))
            except Exception as ex:  # noqa: BLE001
                so = {"error": repr(ex)}
            obs["runs"][tag] = {"rc": rc, "s": dt, "zoo": zoo_version(py), "obs": so}
            dump()
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
