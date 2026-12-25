#!/usr/bin/env python3
"""Runs plan lines (NAME|K=V ...|script args) on pinned core + zoo trees, optional patches per arm. State head only."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
HERE = Path(__file__).resolve().parent
CORE, ZOO = "https://github.com/unslothai/unsloth", "https://github.com/unslothai/unsloth-zoo"


def tree(url, sha, dst, patch = None):
    dst.mkdir(parents = True, exist_ok = True)
    g = ["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "-c", "core.longpaths=true", "-C", str(dst)]
    subprocess.run(g + ["init", "-q"], check = True)
    for i in range(4):
        if subprocess.run(g + ["fetch", "-q", "--depth", "1", url, sha]).returncode == 0:
            break
        time.sleep(20)
    subprocess.run(g + ["checkout", "-q", "FETCH_HEAD"], check = True)
    if patch:
        subprocess.run(g + ["apply", str(patch)], check = True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default = "head")
    ap.add_argument("--checkout", default = "")
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--core-sha", required = True)
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--plan", required = True)
    ap.add_argument("--only", default = "")
    ap.add_argument("--arms", default = "main", help = "main,NAME: NAME uses NAME_core.patch / NAME_zoo.patch beside this file")
    ap.add_argument("--rounds", type = int, default = 1)
    ap.add_argument("--budget-min", type = float, default = 80)
    a = ap.parse_args()
    out = a.out.resolve()
    obs = {"state": a.state, "runs": []}
    save = lambda: out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    save()
    if a.state != "head":
        return 0
    end = time.time() + a.budget_min * 60
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "amdt"
    logs = out.parent / "runs"
    logs.mkdir(parents = True, exist_ok = True)
    arms = a.arms.split(",")
    for n in arms:
        for repo, url, sha in (("core", CORE, a.core_sha), ("zoo", ZOO, a.zoo_sha)):
            p = HERE / f"{n}_{repo}.patch"
            tree(url, sha, work / n / repo, p if p.exists() else None)
    env0 = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "GITHUB_TOKEN", "HF_TOKEN")
            and not k.startswith(("AMD_CI_AUDIT", "UNSLOTH_"))}
    env0.update(PYTHONUTF8 = "1", TOKENIZERS_PARALLELISM = "false", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HOME = str(work / "hf"))
    plan = [x.strip().split("|", 2) for x in (HERE / a.plan).read_text(encoding = "utf-8").splitlines() if x.strip() and x[0] != "#"]
    only = set(filter(None, a.only.split(",")))
    for r in range(a.rounds):
        for name, envs, cmd in plan:
            if only and name not in only:
                continue
            if r and name.startswith(("once_", "only_")):
                continue
            for arm in (arms[-1:] if name.startswith("only_") else arms if r % 2 == 0 else arms[::-1]):
                tag = f"{name}_{arm}_r{r}"
                if time.time() > end:
                    obs.setdefault("skipped", []).append(tag); save()
                    continue
                home = work / f"home_{arm}"
                for d in ("tmp", "AppData/Local", ".cache"):
                    (home / d).mkdir(parents = True, exist_ok = True)
                env = dict(env0, PYTHONPATH = os.pathsep.join([str(work / arm / "core"), str(work / arm / "zoo")]), HOME = str(home),
                           USERPROFILE = str(home), LOCALAPPDATA = str(home / "AppData" / "Local"), XDG_CACHE_HOME = str(home / ".cache"),
                           TMPDIR = str(home / "tmp"), TEMP = str(home / "tmp"), TMP = str(home / "tmp"))
                env.update(x.split("=", 1) for x in envs.split())
                js = logs / f"{tag}.json"
                c = [x.replace("@OUT", str(js)).replace("@RUNS", str(logs)).replace("moe_model", str(work / "moe_model")) for x in cmd.split()]
                t0 = time.time()
                with open(logs / f"{tag}.log", "wb") as fh:
                    try:
                        rc = subprocess.run([a.python, "-u", str(HERE / c[0]), *c[1:]], env = env, stdout = fh, stderr = subprocess.STDOUT,
                                            cwd = str(home), timeout = float(env.get("CELL_S", 1200))).returncode
                    except subprocess.TimeoutExpired:
                        rc = 124
                try:
                    j = json.loads(js.read_text(encoding = "utf-8"))
                except Exception:
                    j = {}
                obs["runs"].append({"tag": tag, "rc": rc, "wall_s": round(time.time() - t0, 1), "phase_s": j.get("phase_s"), "median_step_s": j.get("median_ms"),
                                    "peak_alloc_mb": j.get("peak_mb"), "loss": j.get("loss"), "error": j.get("error")})
                print("==", tag, "rc", rc, round(time.time() - t0), "s", j.get("median_ms"), j.get("error"), flush = True)
                save()
                import shutil
                shutil.rmtree(str(js) + "_t", ignore_errors = True)
    for f in logs.glob("*.pt"):   # gradients: compared here, never shipped
        f.unlink()
    for f in logs.glob("*.trace.json*"):   # large; only small ones travel
        if f.stat().st_size > 40e6:
            f.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
