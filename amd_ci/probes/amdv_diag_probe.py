#!/usr/bin/env python3
"""Two diagnoses in one job on a fresh machine. (1) Gemma 3 bf16: what the first run writes that a second run with an
empty HOME reuses, how many Triton compiles each does, flex against SDPA. (2) Bisect the MoE first-step peak over core."""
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
from amdv_probe import CORE, HERE, MODELS, ZOO, build_moe, tree  # noqa: E402


def scan(roots, since):
    out = {}
    for root in roots:
        for d, dirs, files in os.walk(root, onerror = lambda e: None):
            dirs[:] = [x for x in dirs if x not in (".git", "proc", "sys")]
            for f in files:
                p = os.path.join(d, f)
                try:
                    st = os.lstat(p)
                except OSError:
                    continue
                if st.st_mtime >= since or st.st_ctime >= since:
                    k = "/".join(p.replace("\\", "/").split("/")[:11])
                    c = out.setdefault(k, [0, 0, f])
                    c[0] += 1
                    c[1] += st.st_size
    return sorted(([k, *v] for k, v in out.items()), key = lambda r: -r[2])[:60]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--no-bisect", action = "store_true")
    a = ap.parse_args()
    out = a.out.resolve()
    obs = {"state": a.state, "runs": [], "scan": {}, "bisect": []}
    save = lambda: out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    save()
    if a.state != "head":
        return 0
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "amdv"
    work.mkdir(parents = True, exist_ok = True)
    logs = out.parent / "runs"
    logs.mkdir(exist_ok = True)
    commits = (HERE / "amdv_commits.txt").read_text().split()
    zoo = work / "zoo"
    tree(ZOO, a.zoo_sha, zoo)
    real_home = os.path.expanduser("~")
    obs["env_names"] = sorted(k for k in os.environ if any(x in k for x in ("CACHE", "TRITON", "INDUCTOR", "TORCH", "HIP", "HSA", "AMD_")))
    env0 = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "GITHUB_TOKEN") and
            not k.startswith(("AMD_CI_AUDIT", "UNSLOTH_"))}
    env0.update(HF_HOME = str(work / "hf"), PYTHONUTF8 = "1", TOKENIZERS_PARALLELISM = "false", HF_HUB_DISABLE_PROGRESS_BARS = "1")
    os.environ["HF_HOME"] = str(work / "hf")
    code = ("import sys,datasets\nfrom huggingface_hub import snapshot_download\n"
            "snapshot_download(sys.argv[1])\ndatasets.load_dataset('openai/gsm8k', 'main')\n")
    subprocess.run([a.python, "-c", code, MODELS["sft16"]], env = env0, check = True)

    def run(tag, mode, sha, home, steps, model, *extra):
        core = work / f"core_{sha[:10]}"
        tree(CORE, sha, core)
        home = work / home
        for p in (home / "tmp", home / "AppData" / "Local", home / ".cache", home / "cwd"):
            p.mkdir(parents = True, exist_ok = True)
        env = dict(env0, PYTHONPATH = os.pathsep.join([str(core), str(zoo)]), HOME = str(home), USERPROFILE = str(home),
                   LOCALAPPDATA = str(home / "AppData" / "Local"), XDG_CACHE_HOME = str(home / ".cache"),
                   TMPDIR = str(home / "tmp"), TEMP = str(home / "tmp"), TMP = str(home / "tmp"), AMDV_COUNT_TRITON = "1")
        js, lg = logs / f"{tag}.json", logs / f"{tag}.log"
        t0 = time.time()
        with open(lg, "wb") as fh:
            try:
                rc = subprocess.run([a.python, "-u", str(HERE / "amdv_cell.py"), "--mode", mode, "--out", str(js), "--core",
                                     str(core), "--zoo", str(zoo), "--model", model, "--steps", str(steps), *extra],
                                    env = env, cwd = str(home / "cwd"), stdout = fh, stderr = subprocess.STDOUT, timeout = 1500).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        r = {"tag": tag, "rc": rc, "wall_s": round(time.time() - t0, 1), "arm": sha[:10], "cell": mode}
        if js.is_file():
            r.update(json.loads(js.read_text(encoding = "utf-8")))
        tr = Path(str(js) + ".triton.txt")
        if tr.is_file():
            rows = [x.split() for x in tr.read_text().splitlines()]
            r["triton"] = {"n": len(rows), "sum_s": round(sum(float(x[0]) for x in rows), 1),
                           "top": sorted((float(x[0]), x[1]) for x in rows)[-6:]}
        obs["runs"].append(r)
        save()
        shutil.rmtree(str(js) + "_trainer", ignore_errors = True)
        print(tag, "rc", rc, r["wall_s"], "steps", (r.get("step_s") or [])[:8], "peak", (r.get("step_peak_mb") or [])[:2],
              "triton", r.get("triton"), flush = True)
        return r

    g, head = MODELS["sft16"], commits[-1]
    roots = [str(work), real_home, "/tmp", "/var/tmp", "/dev/shm", str(Path(a.python).resolve().parents[1]), str(Path(a.python).parents[1])]
    roots = [r for r in dict.fromkeys(roots) if os.path.isdir(r)]
    for tag, home, steps, extra in (("flex_first", "g0", 8, ()), ("flex_second", "g1", 8, ()), ("flex_warm", "g1", 8, ()),
                                    ("sdpa_cold", "g2", 30, ("--attn", "sdpa")), ("sdpa_warm", "g2", 30, ("--attn", "sdpa")),
                                    ("flex_30_warm0", "g1", 30, ()), ("flex_30_warm1", "g1", 30, ())):
        t0 = time.time()
        run(tag, "sft16", head, home, steps, g, *extra)
        if tag in ("flex_first", "flex_second"):
            obs["scan"][tag] = scan(roots, t0 - 1)
            save()
    if not a.no_bisect:
        build_moe(work / "moe_model", False)
        n = [0]

        def bad(i):
            n[0] += 1
            r = run(f"bis{n[0]:02d}_{i:02d}_{commits[i][:8]}", "moe", commits[i], f"m{n[0]}", 2, str(work / "moe_model"))
            pk = (r.get("step_peak_mb") or [None])[0]
            obs["bisect"].append([i, commits[i], pk, r["rc"]])
            save()
            if pk is None:
                raise RuntimeError(f"commit {commits[i]} did not run")
            return pk > 2340
        try:
            lo, hi = 0, len(commits) - 1
            assert not bad(lo) and bad(hi), "ends do not differ"
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if bad(mid) else (mid, hi)
            obs["first_bad"] = commits[hi]
            bad(lo), bad(hi)
        except Exception as e:  # noqa: BLE001
            obs["bisect_error"] = repr(e)
    save()
    shutil.rmtree(work, ignore_errors = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
