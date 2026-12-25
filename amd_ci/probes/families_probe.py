#!/usr/bin/env python3
"""Probe: long tool runs and long chats with several model families, on THIS checkout's Studio backend. Observes only."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", required=True, help="repo:file,repo:file (unsloth/ is added)")
    ap.add_argument("--plan", required=True, help="ctx/ctx:task/task[:seeds[:only this model or !not this one[:temp]]] joined by ~")
    ap.add_argument("--seeds", default="1,2"); ap.add_argument("--sampling", default="page"); ap.add_argument("--think", default="0"); ap.add_argument("--variants", action="store_true"); ap.add_argument("--limit", default="240"); ap.add_argument("--budget-min", type=float, default=95)
    ap.add_argument("--base-diff", default=""); ap.add_argument("--base-arms", default="base="); ap.add_argument("--head-arms", default="head=", help="name=flag+flag/name=...")
    ap.add_argument("--job-min", type=float, default=230); a = ap.parse_args(); t0 = time.time(); sys.path.insert(0, str(HERE)); import own_stop; end = own_stop.stop_at(a.state, a.job_min); a.budget_min = min(a.budget_min, (end - t0) / 60 - 2)
    if a.base_diff and a.state == "base":
        subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / a.base_diff)], cwd=a.checkout, check=True)
        print("BASE DIFF", subprocess.run(["git", "diff", "--shortstat"], cwd=a.checkout, capture_output=True, text=True).stdout, flush=True)
    backend = a.checkout.resolve() / "studio" / "backend"; out = a.out.resolve(); rows_file = out.with_suffix(".rows.jsonl")
    home = Path(os.environ.get("AMD_CI_WORK", str(out.parent))) / f"famhome_{a.state}"; home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, STUDIO_BACKEND=str(backend), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), PYTHONPATH=str(HERE), PYTHONUNBUFFERED="1")
    env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    setup, rc, tail = [], 0, []; models = a.models.split(",")
    arms = [x.partition("=")[::2] for x in (a.base_arms if a.state == "base" else a.head_arms).split("/")]
    models = [(m, *arm) for m in models for arm in arms]
    for i, (spec, arm, flags) in enumerate(models):
        env["C_FLAGS"] = flags
        repo, file = spec.split(":"); repo = repo if "/" in repo else "unsloth/" + repo
        for part in a.plan.split("~"):
            ctx, tasks, seeds, only, mode = (part.split(":") + ["", "", ""])[:5]; seeds = seeds or a.seeds; left = a.budget_min - (time.time() - t0) / 60
            if only and any((o.lstrip("!") in f"{spec} arm={arm} ") == o.startswith("!") for o in only.split("&")): continue  # a part for one model or arm, or for all but one
            share = max(left / (len(models) - i), min(left, 25))  # an early part may take more than its even share
            if time.time() > end - 60: setup.append("BUDGET reached, not started: " + part[:60]); continue
            cmd = [sys.executable, str(HERE / "compact_model_eval.py"), "--arm", arm, "--repo", repo, "--file", file, "--ctx", ctx.replace("/", ","), "--seeds", seeds, "--tasks", tasks.replace("/", ","), "--think", a.think, "--sampling", a.sampling, *(["--temporary"] if "temp" in mode else []), *(["--variants"] if a.variants else []), "--out", str(rows_file), "--budget-min", f"{max(share, 2):.1f}", "--limit", a.limit]
            def fresh():  # no folder or database shared by two parts
                n = len(list(home.iterdir())); (home / f"run{n}").mkdir(); return dict(env, EVAL_STUDIO_HOME=str(home / f"run{n}"))
            p = own_stop.run_chats(cmd, end, fresh, rows_file)
            keep = [x for x in p.stdout.splitlines() if x.startswith(("LLAMA_CPP", "SERVER", "LOADED", "FATAL", "BUDGET", "MEASURED", "FLAGS"))]
            setup += [f"{repo.split('/')[1]} {x}" for x in keep] + ([] if p.returncode == 0 else [f"{repo} FATAL rc {p.returncode} {p.stdout[-600:]}"])
            if p.returncode == 7: print(p.stdout[-2000:], flush=True); a.out.write_text(json.dumps({"state": a.state, "rc": 7, "setup": setup, "rows": []})); return 7  # the tips are missing: nothing here would count
            rc = rc or p.returncode; print(f"=== {repo} {part} rc {p.returncode} {time.time() - t0:.0f}s\n" + p.stdout[-5000:], flush=True)
    rows = [json.loads(x) for x in rows_file.read_text(encoding="utf-8").splitlines()] if rows_file.exists() else []
    a.out.write_text(json.dumps({"state": a.state, "rc": rc, "setup": setup, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
