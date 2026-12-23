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
    # crash and crossover round
    "g4_chat_base": (12, ["--model", G4, "--four-bit"]),
    "g4_16bit_chat": (12, ["--model", "unsloth/gemma-3-4b-it"]),
    "g1_padded": (20, ["--model", G1, "--padded"]),
    "g1_f128": (16, ["--model", G1, "--fixed", "128"]),
    "g1_f256": (16, ["--model", G1, "--fixed", "256"]),
    "g1_f250": (16, ["--model", G1, "--fixed", "250"]),
    "g1_f320": (16, ["--model", G1, "--fixed", "320"]),
    "g4_f256": (12, ["--model", G4, "--four-bit", "--fixed", "256"]),
    "g4_f512": (12, ["--model", G4, "--four-bit", "--fixed", "512"]),
    "g4_f500": (12, ["--model", G4, "--four-bit", "--fixed", "500"]),
    "g1_pack512": (20, ["--model", G1, "--pack-seq", "512"]),
    "g1_pack768": (20, ["--model", G1, "--pack-seq", "768"]),
    "g1_cold": (12, ["--model", G1, "--pack-seq", "2048"]),
    "g1_pack2048": (12, ["--model", G1, "--pack-seq", "2048"]),
    "g1_pack4096_math": (8, ["--model", G1, "--pack-seq", "4096", "--sdp-math"]),
    "g4_chat_serial": (6, ["--model", G4, "--four-bit"]),
}
ENVS = {"g1_padded": {"UNSLOTH_DISABLE_AUTO_PADDING_FREE": "1"}, "g4_chat_serial": {"AMD_SERIALIZE_KERNEL": "3", "HIP_LAUNCH_BLOCKING": "1"}}
from amdv_kern_probe import tile  # noqa: E402
from amdv_void import kernels, void  # noqa: E402
ARM_ENV = {"pad0": {"TORCHINDUCTOR_COMPREHENSIVE_PADDING": "0"}, "t32": {"AMDV_TILES": json.dumps(tile(32, 32, 32, 32))},
           "t16": {"AMDV_TILES": json.dumps(tile(16, 16, 16, 16))}, "tmix": {"AMDV_TILES": json.dumps(tile(16, 32, 32, 16))}}
ARM_ENV["tiles64"] = {"UNSLOTH_FLEX_TUNED_BACKWARD": "0"}
ARM_ENV["nodump"] = {"AMDV_NO_DUMP": "1"}
ARM_ENV["blocking"] = {"HIP_LAUNCH_BLOCKING": "1", "AMD_SERIALIZE_KERNEL": "3", "AMD_SERIALIZE_COPY": "3"}
GEM.update({f"g1_seg{i}": (16, ["--model", G1]) for i in range(80)})
ENVS.update({f"g1_seg{i}": {"AMD_COMGR_CACHE": "0", "AMDV_NATIVE_STACK": "1"} for i in range(80)})
ONLY = {"g4_chat_base": ("old", "main", "fix_gemma"), "g1_pack4096_math": ("fix_gemma",), "g4_chat_serial": ("main",)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default = "head")
    ap.add_argument("--checkout", default = "")
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--core-sha", required = True)
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--old", default = "", help = "coresha:zoosha of the 12-18 arm")
    ap.add_argument("--what", default = "moe,gemma")
    ap.add_argument("--moe-arms", default = "main,moe_quiet,moe_static")
    ap.add_argument("--seg", default = "", help = "first:last fresh first runs instead of --cells")
    ap.add_argument("--budget-min", type = float, default = 0)
    ap.add_argument("--gem-arms", default = "")
    ap.add_argument("--rounds", type = int, default = 2)
    ap.add_argument("--cells", default = ",".join(GEM))
    a = ap.parse_args()
    if a.seg:
        a.cells = ",".join(f"g1_seg{i}" for i in range(*map(int, a.seg.split(":"))))
    t_end = time.time() + a.budget_min * 60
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
    env0.update(HF_HOME = str(work / "hf"), PYTHONUTF8 = "1", TOKENIZERS_PARALLELISM = "false", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONFAULTHANDLER = "1")
    os.environ["HF_HOME"] = str(work / "hf")

    def core(arm):
        arm = "main" if arm in ("pad0", "tiles64", "blocking", "nodump") else "tiles_env" if arm in ARM_ENV else arm
        d = work / f"core_{arm}"
        if not d.exists():
            tree(CORE, a.old.split(":")[0] if arm == "old" else a.core_sha, d)
            if arm not in ("main", "old"):
                subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(d), "apply", str(HERE / f"{arm}.patch")], check = True)
        return d

    def run(tag, mode, arm, home, steps, *extra):
        c, home, z = core(arm), work / home, zoo
        if arm == "old":
            z = work / "zoo_old"
            tree(ZOO, a.old.split(":")[1], z)
        for p in (home / "tmp", home / "AppData" / "Local", home / ".cache", home / "cwd"):
            p.mkdir(parents = True, exist_ok = True)
        env = dict(env0, PYTHONPATH = os.pathsep.join([str(c), str(z)]), HOME = str(home), USERPROFILE = str(home),
                   LOCALAPPDATA = str(home / "AppData" / "Local"), XDG_CACHE_HOME = str(home / ".cache"),
                   TMPDIR = str(home / "tmp"), TEMP = str(home / "tmp"), TMP = str(home / "tmp"),
                   # named, not left to HOME: the runners have a Triton cache of their own that every run would share
                   TORCHINDUCTOR_CACHE_DIR = str(home / "inductor"), TRITON_CACHE_DIR = str(home / "triton"), AMD_COMGR_CACHE_DIR = str(home / "comgr"))
        env.update(ENVS.get(next((k for k in ENVS if tag.startswith(k)), ""), {}))
        env.update(ARM_ENV.get(arm, {}))
        js, t0, before = logs / f"{tag}.json", time.time(), kernels(home)
        with open(logs / f"{tag}.log", "wb") as fh:
            try:
                rc = subprocess.run([a.python, "-u", str(HERE / "amdv_cell.py"), "--mode", mode, "--out", str(js), "--core", str(c),
                                     "--zoo", str(z), "--steps", str(steps), *extra], env = env, cwd = str(home / "cwd"),
                                    stdout = fh, stderr = subprocess.STDOUT, timeout = 2400).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        r = {"tag": tag, "arm": arm, "rc": rc, "wall_s": round(time.time() - t0, 1)}
        if js.is_file():
            r.update(json.loads(js.read_text(encoding = "utf-8")))
        r["kernels"] = kernels(home)
        if "_seg" in tag:
            r["void"] = void(r, before, r["kernels"], 10 if rc == 0 else 1)
        obs["runs"].append(r)
        save()
        shutil.rmtree(str(js) + "_trainer", ignore_errors = True)
        if "_seg" in tag:
            shutil.rmtree(home, ignore_errors = True)
        print(tag, "rc", rc, r["wall_s"], "attn", r.get("attn"), "med", r.get("median_step_s"), "train", r.get("train_s"), "peak",
              r.get("peak_alloc_mb"), (r.get("step_peak_mb") or [])[:2], "loss", (r.get("loss") or [None])[-1], "gen", r.get("gen2_s"),
              str(r.get("error"))[:200], "kernels", r["kernels"], flush = True)
        if r.get("void"):
            obs["void"] = r["void"]
            save()
            raise SystemExit("VOID: " + r["void"])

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
                arms = tuple(a.gem_arms.split(",")) if a.gem_arms else ONLY.get(cell, ("fix_gemma", "main"))
                for arm in arms[::-1] if rnd % 2 else arms:
                    if a.budget_min and time.time() > t_end:
                        continue
                    run(f"{cell}_{rnd}_{arm}", "gem", arm, f"{cell}{arm}", steps, *extra)
    shutil.rmtree(work, ignore_errors = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
