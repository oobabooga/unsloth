#!/usr/bin/env python3
"""Probe: Thinking on, the same model and tree with other sampling values. --base / --head: repo:file@arm@T-P, several joined by ~. Observes only."""
import argparse, glob, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base", required=True); ap.add_argument("--head", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--raw", default=""); ap.add_argument("--raw-min", default="50"); ap.add_argument("--limit", default="600"); ap.add_argument("--flags", default="", help="more C_FLAGS, such as +page"); ap.add_argument("--budget-min", type=float, default=105)
    ap.add_argument("--job-min", type=float, default=230); a = ap.parse_args(); t0 = time.time(); import own_stop; end = own_stop.stop_at(a.state, a.job_min); a.budget_min = min(a.budget_min, (end - t0) / 60 - 2); os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", "")
    from compact_model_eval import pin_llama_cpp
    server = sorted(glob.glob(os.path.join(pin_llama_cpp(), "**", "llama-server"), recursive=True))[0]; out = a.out.resolve(); rows_file = out.with_suffix(".rows.jsonl"); raw_file = out.with_suffix(".raw.jsonl"); home = Path(os.environ.get("AMD_CI_WORK", str(out.parent))) / f"samphome_{a.state}"; home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, STUDIO_BACKEND=str(a.checkout.resolve() / "studio" / "backend"), PYTHONPATH=str(HERE), PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf")); setup, rc = [], 0; cells = (a.base if a.state == "base" else a.head).split("~")
    for i, cell in enumerate(cells):
        spec, arm, samp = cell.split("@"); repo, file = spec.split(":"); repo = "unsloth/" + repo; todo = []
        if a.raw != "none": todo.append([sys.executable, str(HERE / "sampling_ab.py"), "--server", server, "--repo", repo, "--file", file, "--arm", arm, "--sampling", samp, "--out", str(raw_file), "--budget-min", a.raw_min, *a.raw.split()])
        for part in [] if a.plan == "none" else a.plan.split("~"):
            ctx, tasks, seeds = part.split(":"); left = (a.budget_min - (time.time() - t0) / 60) / (len(cells) - i)
            todo.append([sys.executable, str(HERE / "compact_model_eval.py"), "--arm", arm, "--repo", repo, "--file", file, "--ctx", ctx.replace("/", ","), "--seeds", seeds, "--tasks", tasks.replace("/", ","), "--think", "1", "--out", str(rows_file), "--sampling", "page", "--limit", a.limit, "--budget-min", "{left}"])
        for cmd in todo:
            if time.time() > end - 60: setup.append(f"{repo} {arm} BUDGET reached, not started"); continue
            def fresh():
                n = len(list(home.iterdir())); (home / f"run{n}").mkdir(); return dict(env, EVAL_STUDIO_HOME=str(home / f"run{n}"), C_FLAGS=f"sampling-{samp}{a.flags}")
            left = (a.budget_min - (time.time() - t0) / 60) / (len(cells) - i); t1 = time.time()
            p = own_stop.run_chats([c.replace("{left}", f"{max(left, 2):.1f}") for c in cmd], end, fresh, rows_file); rc = rc or p.returncode
            if p.returncode == 7: print(p.stdout[-2000:], flush=True); a.out.write_text(json.dumps({"state": a.state, "rc": 7, "setup": setup, "rows": []})); return 7
            setup += [f"{repo} {arm} {x}" for x in p.stdout.splitlines() if x.startswith(("LOADED", "FATAL", "BUDGET", "FLAGS SAMPLING", "FLAGS FIRST", "FLAGS HANG", "RAW"))] + ([] if p.returncode == 0 else [f"FATAL rc {p.returncode} {p.stdout[-900:]}"]); print(f"=== {cell} rc {p.returncode} {(time.time() - t1) / 60:.1f} min\n" + p.stdout[-3500:], flush=True)
    rows = [json.loads(x) for f in (rows_file, raw_file) if f.exists() for x in open(f, encoding="utf-8")]
    a.out.write_text(json.dumps({"state": a.state, "rc": rc, "setup": setup, "rows": [{k: r.get(k) for k in ("arm", "model", "kind", "ctx", "task", "seed", "n", "correct", "secs", "err", "error")} for r in rows]}, ensure_ascii=False), encoding="utf-8"); return 0
if __name__ == "__main__": sys.exit(main())
