#!/usr/bin/env python3
"""Rows above 512 tokens on ROCm: exact static flex (today), whole blocks, symbolic lengths. Gradients, then times."""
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
from amdv_probe import CORE, HERE, ZOO, tree  # noqa: E402
from rocm_probe import PT, SKIP  # noqa: E402
from amdv_void import kernels, void  # noqa: E402

G1, G4 = "unsloth/gemma-3-1b-it", "unsloth/gemma-3-4b-it-unsloth-bnb-4bit"
TORCH = {"r714": ("2.14.1+rocm7.14", "0.29.1+rocm7.14", PT + "rocm7.14"),
         "r102": ("2.16.0+rocm10.2", "0.29.2+rocm10.0", PT + "rocm10.2")}
OFF = {"UNSLOTH_ROCM_FLEX_WHOLE_BLOCKS": "0"}
ARMS = {"static": OFF, "blocks": {}, "count": {}, "static32": OFF, "count32": {}, "dyn": {**OFF, "UNSLOTH_ROCM_FLEX_STATIC": "0"}, "dyn64": {**OFF, "UNSLOTH_ROCM_FLEX_STATIC": "0", "UNSLOTH_FLEX_TUNED_BACKWARD": "0"}, "dynblocks": {"UNSLOTH_ROCM_FLEX_STATIC": "0"}}
CELLS = {  # training: changing lengths, then one length over and over
    "g1_long": (16, ["--model", G1, "--pack-seq", "512"]),
    "g1_2k": (12, ["--model", G1, "--pack-seq", "1024"]),
    "g1_4k": (8, ["--model", G1, "--pack-seq", "2048"]),
    "g4_long": (12, ["--model", G4, "--four-bit", "--join", "4"]),
    **{f"g1_f{n}": (16, ["--model", G1, "--fixed", str(n)]) for n in (257, 300, 321, 385, 513, 600, 769, 1025, 1500, 2049)},
    **{f"g4_f{n}": (10, ["--model", G4, "--four-bit", "--fixed", str(n)]) for n in (513, 641, 1025)},
}
for name, model, full, other in (("g1_alt514", G1, 300, 257), ("g1_alt1026", G1, 600, 513), ("g1_alt2050", G1, 1100, 1025), ("g4_alt", G4, 600, 513)):
    CELLS[name] = (24 if model is G1 else 14, ["--model", model, "--fixed", str(full), "--alt", str(other)] + (["--four-bit"] if model is G4 else []))
for name in ("g1_alt514", "g1_alt1026", "g1_alt2050", "g4_alt"):   # long enough for a returning length to earn its own kernel
    CELLS[name + "_l"] = (100, CELLS[name][1])
TINY = "hf-internal-testing/tiny-random-Gemma3ForCausalLM"   # small heads: the case symbolic lengths first failed on (24 tokens after 32)
MODELS = {"g1": G1, "g4": G4, "tiny": TINY, "g4f": "unsloth/gemma-3-4b-it"}
BATCH = {"tiny": "right:32,right:24,packed:32,packed:24,left:24,right:131,packed:200,packed:640,right:256",
         "g4f": "right:600,right:700,left:650,left:1030,right:514,left:777",
         "g1": "packed:600,packed:700,right:600,right:777,left:650,left:1030,packed:1030,right:514,packed:1531,packed:32,packed:24,right:24,packed:640",
         "g4": "right:600,right:700,left:650,left:1030,right:514,right:32,right:24,left:640"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default = "head")
    ap.add_argument("--checkout", default = "")
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--core-sha", required = True)
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--torches", default = "inst")
    ap.add_argument("--grad", default = "", help = "models: g1,g4")
    ap.add_argument("--grad-arms", default = "static,blocks,dyn")
    ap.add_argument("--cells", default = "")
    ap.add_argument("--rounds", type = int, default = 1, help = "runs per arm after the first")
    ap.add_argument("--arms", default = "blocks,static")
    ap.add_argument("--budget-min", type = float, default = 130)
    a = ap.parse_args()
    out = a.out.resolve()
    obs = {"state": a.state, "install": {}, "grad": {}, "runs": []}
    save = lambda: out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    save()
    if a.state != "head":
        return 0
    t_end = time.time() + a.budget_min * 60
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "alen"
    work.mkdir(parents = True, exist_ok = True)
    logs = out.parent / "runs"
    logs.mkdir(exist_ok = True)
    core, zoo = work / "core", work / "zoo"
    tree(CORE, a.core_sha, core)
    tree(ZOO, a.zoo_sha, zoo)
    subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(core), "apply", str(HERE / "whole.patch")], check = True)
    env0 = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "GITHUB_TOKEN", "HF_TOKEN", "PIP_CONSTRAINT",
            "UV_CONSTRAINT", "VIRTUAL_ENV") and not k.startswith(("AMD_CI_AUDIT", "UNSLOTH_"))}
    env0.update(PYTHONUTF8 = "1", TOKENIZERS_PARALLELISM = "false", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONFAULTHANDLER = "1",
                HF_HOME = str(work / "hf"), UV_SKIP_WHEEL_FILENAME_CHECK = "1")
    pys = {}
    for n in a.torches.split(","):
        if n == "inst":
            pys[n] = a.python
            continue
        if not (work / "uv").exists():
            subprocess.run([a.python, "-m", "pip", "install", "-q", "--no-deps", "--target", str(work / "uv"), "uv==0.13.5"], check = True, env = env0)
            code = ("import importlib.metadata as m, json\nfor x in m.distributions():\n"
                    "    u = x.read_text('direct_url.json'); u = json.loads(u).get('url') if u else None\n"
                    "    print(json.dumps([x.metadata['Name'], x.version, u]))")
            have = [json.loads(x) for x in subprocess.run([a.python, "-c", code], capture_output = True, text = True).stdout.splitlines()]
            (work / "req.txt").write_text("\n".join(sorted({f"{p} @ {u}" if u else f"{p}=={v}" for p, v, u in have
                                                            if p and not SKIP.match(p) and not (u or "").startswith("file:")})), encoding = "utf-8")
        uv, v, (tv, vv, idx) = str(work / "uv" / "bin" / "uv"), work / f"venv_{n}", TORCH[n]
        py = str(v / "bin" / "python")
        with open(logs / f"install_{n}.log", "wb") as fh:
            rcs = [subprocess.run(c, stdout = fh, stderr = subprocess.STDOUT, env = env0).returncode for c in (
                [uv, "venv", "-q", "--python", a.python, str(v)],
                [uv, "pip", "install", "--python", py, "--default-index", "https://pypi.org/simple", "--index", idx, f"torch=={tv}", f"torchvision=={vv}"],
                [uv, "pip", "install", "--python", py, "--no-deps", "-r", str(work / "req.txt")],
                [uv, "pip", "install", "--python", py, "--no-deps", "unsloth", "unsloth_zoo"],
                [uv, "pip", "install", "--python", py, "psutil"])]
        got = subprocess.run([py, "-c", "import torch, triton; print(torch.__version__, torch.version.hip, triton.__version__)"], env = env0, capture_output = True, text = True)
        obs["install"][n] = {"rcs": rcs, "got": got.stdout.strip() or got.stderr[-300:]}
        print("install", n, obs["install"][n], flush = True)
        save()
        if got.stdout.startswith(tv):
            pys[n] = py
    if not pys:
        raise SystemExit("no torch environment")

    def call(py, script, home, tag, extra_env, *args, first = False):
        for p in (home / "tmp", home / "AppData" / "Local", home / ".cache", home / "cwd"):
            p.mkdir(parents = True, exist_ok = True)
        env = dict(env0, PYTHONPATH = os.pathsep.join([str(core), str(zoo)]), HOME = str(home), USERPROFILE = str(home),
                   LOCALAPPDATA = str(home / "AppData" / "Local"), XDG_CACHE_HOME = str(home / ".cache"),
                   AMD_COMGR_CACHE_DIR = str(home / "comgr"), TRITON_CACHE_DIR = str(home / "triton"),
                   TORCHINDUCTOR_CACHE_DIR = str(home / "inductor"),
                   TMPDIR = str(home / "tmp"), TEMP = str(home / "tmp"), TMP = str(home / "tmp"), **extra_env)
        js, t0, before = logs / f"{tag}.json", time.time(), kernels(home)
        with open(logs / f"{tag}.log", "wb") as fh:
            try:
                rc = subprocess.run([py, "-u", str(HERE / script), "--out", str(js), "--core", str(core), *args], env = env,
                                    cwd = str(home / "cwd"), stdout = fh, stderr = subprocess.STDOUT, timeout = 1500).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        r = {"tag": tag, "rc": rc, "wall_s": round(time.time() - t0, 1)}
        if js.is_file():
            r.update(json.loads(js.read_text(encoding = "utf-8")))
        r["kernels"] = kernels(home)
        if first:
            why = void(r, before, r["kernels"], 1)
            if not why and script == "amdv_grad.py" and rc == 0 and not r.get("flex_lengths"):
                why = f"{tag}: no call reached flex_attention"
            if why:
                obs["void"], obs["void_run"] = why, r
                save()
                raise SystemExit("VOID: " + why)
        return r

    cmp = ("import sys, json, torch\nfiles = sys.argv[1:]\nr = torch.load(files[0])\nfor f in files[1:]:\n"
           "    g = torch.load(f)\n    d = [((x - y).norm() / y.norm()).item() for x, y in zip(g, r)]\n"
           "    c = [torch.cosine_similarity(x, y, dim = 0).item() for x, y in zip(g, r)]\n"
           "    print(json.dumps([f, [round(x, 4) for x in d], [round(x, 6) for x in c]]))\n")
    for n, py in pys.items():
        for m in filter(None, a.grad.split(",")):
            base = ["--model", MODELS[m], "--batches", BATCH[m]] + (["--four-bit"] if m == "g4" else [])
            files = []
            for arm in ["ref32", "sdpa", *a.grad_arms.split(",")]:
                if time.time() > t_end:
                    obs.setdefault("skipped", []).append(f"grad {n} {m} {arm}")
                    continue
                tag = f"grad_{n}_{m}_{arm}"
                ex = ["--attn", "sdpa" if arm in ("ref32", "sdpa") else "flex_attention"] + (["--float32"] if arm.endswith("32") else [])
                r = call(py, "amdv_grad.py", work / f"hg_{n}_{m}_{arm}", tag, dict(ARMS.get(arm, {}), UNSLOTH_ROCM_SHORT_ROW_SDPA = "0"), *base, *ex, first = arm in ARMS)
                obs["grad"][tag] = r
                print(tag, "rc", r["rc"], r["wall_s"], [(x["batch"], round(x["loss"], 4), round(x["gnorm"], 3), x["finite"], x["s"], x["flex"]) for x in r.get("rows", [])],
                      r.get("static_stats"), r.get("graphs"), str(r.get("error"))[:300], flush = True)
                if r["rc"] == 1 and arm in ("ref32", "sdpa"):
                    obs["void"] = f"{tag}: the reference did not run: {r.get('error')}"
                    save()
                    raise SystemExit("VOID: " + obs["void"])
                if (logs / f"{tag}.json.pt").is_file():
                    files.append(str(logs / f"{tag}.json.pt"))
                save()
            for ref in ("ref32", "static", "static32"):
                lead = [f for f in files if f.endswith(f"_{ref}.json.pt")]
                rest = [f for f in files if f not in lead]
                if lead and rest:
                    p = subprocess.run([py, "-c", cmp, *lead, *rest], env = env0, capture_output = True, text = True)
                    rows = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("[")]
                    obs["grad"][f"against_{ref}_{n}_{m}"] = {Path(f).name.split(".")[0]: {"rel": d, "cos": c} for f, d, c in rows} or p.stderr[-500:]
                    print("against", ref, obs["grad"][f"against_{ref}_{n}_{m}"], flush = True)
            for f in files:
                os.remove(f)
            save()
    arms = a.arms.split(",")
    for cell in filter(None, a.cells.split(",")):
        steps, extra = CELLS[cell]
        for n, py in pys.items():
            for rnd in range(a.rounds + 1):
                for arm in arms[::-1] if rnd % 2 else arms:
                    if time.time() > t_end:
                        obs.setdefault("skipped", []).append(f"{cell} {n} {rnd} {arm}")
                        continue
                    tag = f"{cell}_{n}_{rnd}_{arm}"
                    r = call(py, "amdv_cell.py", work / f"h_{cell}_{n}_{arm}", tag, dict(ARMS[arm], AMDV_COUNT_TRITON = "1", AMDV_NO_DUMP = "1"),
                             "--mode", "gem", "--zoo", str(zoo), "--steps", str(steps), *extra, first = rnd == 0)
                    r["arm"] = arm
                    obs["runs"].append(r)
                    save()
                    shutil.rmtree(str(logs / f"{tag}.json_trainer"), ignore_errors = True)
                    print(tag, "rc", r["rc"], r["wall_s"], "med", r.get("median_step_s"), "train", r.get("train_s"), "peak", r.get("peak_alloc_mb"),
                          "loss", (r.get("loss") or [None])[-1], "data", (r.get("data") or {}).get("len8") if isinstance(r.get("data"), dict) else None,
                          str(r.get("error"))[:200], flush = True)
    save()
    shutil.rmtree(work, ignore_errors = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
