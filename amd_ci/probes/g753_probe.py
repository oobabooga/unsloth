#!/usr/bin/env python3
"""G753 probe (MoE autotune cold cost on gfx1151) at one unsloth state. Observes only; JSON via --out.

0. Once per job: unsloth-zoo main (git, --no-deps) into the venv; a 2-layer real-width Qwen3-30B-A3B bf16 copy.
1. Training arms in fresh processes, each with its own HOME (so its own ~/.cache/unsloth/moe_autotune) and
   Triton / Inductor / compile caches: cold (every cache wiped), warm1, warm2 (all caches kept).
2. Shape sweep (g753_sweep.py): the checkout's MoE autotune for common MoE layer shapes on fresh caches,
   recording every benched config (time per config, compile and bench seconds).
The state's checkout is first on PYTHONPATH (differential.py), so each arm imports its own unsloth.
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


def sh(cmd, log: Path, timeout: int, env=None, cwd=None):
    t = time.time()
    with open(log, "ab") as fh:
        fh.write(("\n$ " + " ".join(map(str, cmd)) + "\n").encode())
        fh.flush()
        try:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout, env=env, cwd=cwd).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return rc, round(time.time() - t, 1)


def tagged(log: Path, tag: str):
    txt = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    for line in txt.splitlines():
        if line.startswith(tag + " "):
            return json.loads(line[len(tag) + 1:]), txt
    return None, txt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--train-states", default="base,head")
    ap.add_argument("--sweep-states", default="base,head")
    ap.add_argument("--sweep-budget", type=float, default=3600)
    ap.add_argument("--sweep-only", default="")
    ap.add_argument("--arms", default="cold,warm1,warm2")
    ap.add_argument("--zoo-cell-states", default="head")
    ap.add_argument("--zoo-pytest", action="store_true")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=12)
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent / f"g753_{args.state}"
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.get("AMD_CI_WORK") or args.out.parent.parent).resolve()
    shared = work / "g753_shared"
    shared.mkdir(parents=True, exist_ok=True)
    obs: dict = {"state": args.state, "checkout": args.checkout, "_skipped": []}
    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=args.checkout, capture_output=True,
                                     text=True).stdout.strip()

    def dump():
        args.out.write_text(json.dumps(obs, indent=1, default=str), encoding="utf-8")

    py = args.python
    setup_log = shared / "setup.log"
    marker = shared / ".zoo_ready"
    if not marker.is_file():
        uv = shutil.which("uv")
        cmd = ([uv, "pip", "install", "--python", py] if uv else [py, "-m", "pip", "install", "-q"]) + [
            "--no-deps", "--reinstall", "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo@main"]
        rc, _ = sh(cmd, setup_log, 1800)
        obs["zoo_install_rc"] = rc
        if rc == 0:
            marker.write_text("ok", encoding="utf-8")
    model = shared / "model"
    hf_home = shared / "hf"
    base_env = dict(os.environ)
    base_env.update(HF_HOME=str(hf_home), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="8",
                    PYTHONPATH=os.pathsep.join([str(HERE)] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    for k in ("UNSLOTH_MOE_BACKEND", "UNSLOTH_MOE_AUTOTUNE_FULL", "UNSLOTH_MOE_DISABLE_AUTOTUNE",
              "UNSLOTH_COMPILE_DISABLE", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        base_env.pop(k, None)
    if not (model / "config.json").is_file():
        rc, s = sh([py, str(HERE / "g753_build.py"), str(model)], setup_log, 1800, env=base_env, cwd=str(shared))
        obs["build"] = {"rc": rc, "s": s}
    obs["setup_log_tail"] = setup_log.read_text(encoding="utf-8", errors="replace")[-2500:] if setup_log.is_file() else ""
    dump()

    cache = shared / f"cache_{args.state}"

    def arm_env(sub: str):
        e = dict(base_env)
        e.update(HOME=str(cache / "home"), TRITON_CACHE_DIR=str(cache / "triton"),
                 TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), UNSLOTH_COMPILE_LOCATION=str(cache / "ucc"),
                 HF_HUB_OFFLINE="1")
        (cache / "home").mkdir(parents=True, exist_ok=True)
        (cache / sub).mkdir(parents=True, exist_ok=True)
        return e

    obs["train"] = {}
    if args.state in args.train_states.split(",") and (model / "config.json").is_file():
        for arm in args.arms.split(","):
            if arm == "cold" and cache.exists():
                shutil.rmtree(cache)
            env = arm_env("work_" + arm)
            log = out_dir / f"train_{arm}.log"
            rc, s = sh([py, "-u", str(HERE / "g753_train.py"), str(model), str(args.seq), str(args.steps),
                        str(cache / ("work_" + arm))], log, 3600, env=env, cwd=str(cache / ("work_" + arm)))
            res, txt = tagged(log, "G753RES")
            obs["train"][arm] = {"rc": rc, "proc_s": s, "res": res, "tail": None if res else txt[-4000:],
                                 "backend_lines": [ln for ln in txt.splitlines() if "MoE backend" in ln][:3]}
            dump()
    else:
        obs["_skipped"].append("train")

    if args.state in args.sweep_states.split(","):
        scache = shared / f"sweep_cache_{args.state}"
        if scache.exists():
            shutil.rmtree(scache)
        e = dict(base_env)
        e.update(HOME=str(scache / "home"), TRITON_CACHE_DIR=str(scache / "triton"))
        (scache / "home").mkdir(parents=True, exist_ok=True)
        log = out_dir / "sweep.log"
        rc, s = sh([py, "-u", str(HERE / "g753_sweep.py"), str(args.sweep_budget), args.sweep_only], log, 7200,
                   env=e, cwd=str(scache))
        res, txt = tagged(log, "G753SWEEP")
        obs["sweep"] = {"rc": rc, "proc_s": s, "res": res, "tail": None if res else txt[-4000:]}
    else:
        obs["_skipped"].append("sweep")
    if args.state in args.zoo_cell_states.split(","):
        zc = shared / "zoo_cell"
        zc.mkdir(parents=True, exist_ok=True)
        e = dict(base_env)
        e.update(HOME=str(zc / "home"), TRITON_CACHE_DIR=str(zc / "triton"))
        (zc / "home").mkdir(parents=True, exist_ok=True)
        log = out_dir / "zoo3319_cell.log"
        rc, s = sh([py, "-u", str(HERE / "g753_zoo3319_cell.py"), "1500"], log, 2400, env=e, cwd=str(zc))
        res, txt = tagged(log, "Z3319")
        obs["zoo3319"] = {"rc": rc, "proc_s": s, "res": res, "tail": None if res else txt[-4000:]}
        dump()
    if args.state in args.zoo_cell_states.split(",") and args.zoo_pytest:
        zc = shared / "zoo_cell"
        e = dict(base_env)
        e.update(HOME=str(zc / "home"), TRITON_CACHE_DIR=str(zc / "triton"))
        log = out_dir / "zoo3319_cell.log"
        # zoo GPU kernel suites with the ROCm skip removed from needs_kernel (main's copies, run as-is otherwise).
        src = zc / "zoo_src"
        if not src.exists():
            sh(["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth-zoo", str(src)], log, 600)
        tdir = zc / "tests_rocm"
        tdir.mkdir(exist_ok=True)
        picked = []
        for name in ("test_moe_grouped_triton_generic.py", "test_moe_lora_fold.py"):
            f = src / "tests" / name
            if f.is_file():
                txt = f.read_text(encoding="utf-8").replace(" or torch.version.hip is not None", "")
                (tdir / name).write_text(txt, encoding="utf-8")
                picked.append(name)
        pt = {}
        for name in picked:
            junit = out_dir / f"zoo_{name}.xml"
            rc, s = sh([py, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider",
                        f"--junitxml={junit}", str(tdir / name)], out_dir / f"zoo_{name}.log", 2400, env=e,
                       cwd=str(tdir))
            rec = {"rc": rc, "s": s, "failed": [], "n": {}}
            try:
                import xml.etree.ElementTree as ET
                root = ET.parse(junit).getroot()
                for tc in root.iter("testcase"):
                    kind = "passed"
                    for child in tc:
                        if child.tag in ("failure", "error"):
                            kind = "failed"
                            rec["failed"].append(f"{tc.get('name')}: {(child.get('message') or '')[:200]}")
                        elif child.tag == "skipped":
                            kind = "skipped"
                    rec["n"][kind] = rec["n"].get(kind, 0) + 1
            except Exception as ex:  # noqa: BLE001
                rec["parse_error"] = repr(ex)[:200]
            pt[name] = rec
        obs["zoo_rocm_pytest"] = pt
    if not obs["_skipped"]:
        obs.pop("_skipped")
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
