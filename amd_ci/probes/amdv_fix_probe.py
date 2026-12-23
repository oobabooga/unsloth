#!/usr/bin/env python3
"""Candidate fixes on the real card, each against the unpatched tree, interleaved, orders swapped per round."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amdv_probe import CORE, HERE, ZOO, build_moe, tree  # noqa: E402

G1, G4 = "unsloth/gemma-3-1b-it", "unsloth/gemma-3-4b-it-unsloth-bnb-4bit"
GEM = {  # cell -> (steps, extra)
    "g1_chat": (40, ["--model", G1, "--gen"]),
    "g1_pack1024": (16, ["--model", G1, "--pack-seq", "1024"]),
    "g1_pack4096": (10, ["--model", G1, "--pack-seq", "4096"]),
    "g4_4bit_chat": (20, ["--model", G4, "--four-bit", "--gen"]),
    "g4_4bit_pack2048": (10, ["--model", G4, "--four-bit", "--pack-seq", "2048"]),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default = "head")
    ap.add_argument("--checkout", default = "")
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--core-sha", required = True)
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--what", default = "moe,gemma")
    ap.add_argument("--moe-arms", default = "main,moe_quiet,moe_static")
    ap.add_argument("--rounds", type = int, default = 2)
    ap.add_argument("--cells", default = ",".join(GEM))
    a = ap.parse_args()
    out = a.out.resolve()
    obs = {"state": a.state, "runs": []}
    save = lambda: out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    save()
    if a.state != "head":
        return 0
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "amdv"
    work.mkdir(parents = True, exist_ok = True)
    logs = out.parent / "runs"
    logs.mkdir(exist_ok = True)
    zoo = work / "zoo"
    tree(ZOO, a.zoo_sha, zoo)
    env0 = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "GITHUB_TOKEN") and
            not k.startswith(("AMD_CI_AUDIT", "UNSLOTH_"))}
    env0.update(HF_HOME = str(work / "hf"), PYTHONUTF8 = "1", TOKENIZERS_PARALLELISM = "false", HF_HUB_DISABLE_PROGRESS_BARS = "1")
    os.environ["HF_HOME"] = str(work / "hf")

    def core(arm):
        d = work / f"core_{arm}"
        if not d.exists():
            tree(CORE, a.core_sha, d)
            if arm != "main":
                subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(d), "apply", str(HERE / f"{arm}.patch")], check = True)
        return d

    def run(tag, mode, arm, home, steps, *extra):
        c, home = core(arm), work / home
        for p in (home / "tmp", home / "AppData" / "Local", home / ".cache", home / "cwd"):
            p.mkdir(parents = True, exist_ok = True)
        env = dict(env0, PYTHONPATH = os.pathsep.join([str(c), str(zoo)]), HOME = str(home), USERPROFILE = str(home),
                   LOCALAPPDATA = str(home / "AppData" / "Local"), XDG_CACHE_HOME = str(home / ".cache"),
                   TMPDIR = str(home / "tmp"), TEMP = str(home / "tmp"), TMP = str(home / "tmp"))
        js, t0 = logs / f"{tag}.json", time.time()
        with open(logs / f"{tag}.log", "wb") as fh:
            try:
                rc = subprocess.run([a.python, "-u", str(HERE / "amdv_cell.py"), "--mode", mode, "--out", str(js), "--core", str(c),
                                     "--zoo", str(zoo), "--steps", str(steps), *extra], env = env, cwd = str(home / "cwd"),
                                    stdout = fh, stderr = subprocess.STDOUT, timeout = 2400).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        r = {"tag": tag, "arm": arm, "rc": rc, "wall_s": round(time.time() - t0, 1)}
        if js.is_file():
            r.update(json.loads(js.read_text(encoding = "utf-8")))
        obs["runs"].append(r)
        save()
        shutil.rmtree(str(js) + "_trainer", ignore_errors = True)
        print(tag, "rc", rc, r["wall_s"], "attn", r.get("attn"), "med", r.get("median_step_s"), "train", r.get("train_s"), "peak",
              r.get("peak_alloc_mb"), (r.get("step_peak_mb") or [])[:2], "loss", (r.get("loss") or [None])[-1], "gen", r.get("gen2_s"),
              str(r.get("error"))[:200], flush = True)

    if "moe" in a.what:
        build_moe(work / "moe_model", False)
        arms = a.moe_arms.split(",")
        run("moe_fill_main", "moe", "main", "mfill", 2, "--model", str(work / "moe_model"))   # fills the runner's Triton cache
        for rnd in range(a.rounds):
            for arm in arms if rnd % 2 == 0 else arms[::-1]:
                run(f"moe_{rnd}_{arm}", "moe", arm, f"m{rnd}{arm}", 2, "--model", str(work / "moe_model"))
    if "gemma" in a.what:
        for cell, (steps, extra) in ((c, GEM[c]) for c in a.cells.split(",")):
            for rnd in range(a.rounds + 1):    # round 0 is the first run a user sees: nothing compiled yet
                for arm in ("main", "fix_gemma") if rnd % 2 else ("fix_gemma", "main"):
                    run(f"{cell}_{rnd}_{arm}", "gem", arm, f"{cell}{arm}", steps, *extra)
    shutil.rmtree(work, ignore_errors = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
