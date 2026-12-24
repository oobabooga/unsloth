#!/usr/bin/env python3
"""Probe: the first load of the text embedder in a fresh process and a fresh home, alone and while the sandbox check forks the process."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
import agent_mem_probe as M
HERE = Path(__file__).resolve().parent
def main():
    M.get_pyspy(); ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--plan", default="embed:5,fork:40,both:40")
    a = ap.parse_args(); runs, setup = [], []
    for mode, n in (x.split(":") for x in a.plan.split(",")):
        if "@" in mode:
            mode, only = mode.split("@")
            if only != a.state: continue
        for k in range(int(n)):
            log = a.out.resolve().with_suffix(f".{mode}_{k}.json.log"); home = a.out.resolve().parent / f"freezehome_{a.state}"; shutil.rmtree(home, ignore_errors=True); home.mkdir(parents=True)
            env = dict(os.environ, STUDIO_BACKEND=str(a.checkout.resolve() / "studio" / "backend"), UNSLOTH_STUDIO_HOME=str(home), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1", STACKS=str(log) + ".child.log", **({"OPENBLAS_NUM_THREADS": "1"} if mode == "stuckone" else {})); t = time.time()
            with open(log, "w") as f: rc = M.guarded([sys.executable, str(HERE / ("ebatch_one.py" if mode == "speed" else "stuck_one.py" if mode.startswith("stuck") else "freeze_one.py")), mode], env=env, stdout=f, stderr=subprocess.STDOUT, timeout=900 if mode == "speed" else 120, quiet=200 if mode == "speed" else 60)
            text = log.read_text(errors="replace"); last = text.strip().splitlines()[-1:] or [""]; print("\n".join(x[:300] for x in text.splitlines() if x.startswith(("RES", "CPUS", "MODEL", "ENCODED", "DONE", "OK", "STUCK"))), flush=True); runs.append(dict(when=mode, key=str(k), seed="1", ok=rc == 0 and ("DONE" in last[0] or last[0].startswith("OK")), rc=rc, secs=round(time.time() - t, 1), last=last[0][:200])); print(runs[-1], flush=True)
            setup += [x for x in text.splitlines() if x.startswith("TREE")][:1] if k == 0 else []
            
            a.out.write_text(json.dumps(dict(state=a.state, rc=0, setup=setup, runs=runs), indent=1))
    return 0
if __name__ == "__main__": sys.exit(main())
