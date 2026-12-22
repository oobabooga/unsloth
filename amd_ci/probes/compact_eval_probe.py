#!/usr/bin/env python3
"""Probe: run the unattended multi-reset reading tasks on THIS checkout's Studio backend with a real GGUF. Observes only."""
import argparse, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True)
    ap.add_argument("--ctx", default="4096,8192"); ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--tasks", default="six_facts,one_fact_after_chat,six_sites"); ap.add_argument("--think", default="0"); ap.add_argument("--temporary", action="store_true"); ap.add_argument("--limit", default="300"); ap.add_argument("--budget-min", default="75")
    a = ap.parse_args()
    backend = a.checkout.resolve() / "studio" / "backend"
    rows_file = a.out.resolve().with_suffix(".rows.jsonl")
    home = a.out.resolve().parent / f"evalhome_{a.state}"
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, STUDIO_BACKEND=str(backend), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""),
               RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1")
    env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    cmd = [sys.executable, str(HERE / "compact_model_eval.py"), "--arm", a.state, "--repo", a.repo, "--file", a.file, "--ctx", a.ctx,
           "--seeds", a.seeds, "--tasks", a.tasks, "--think", a.think, "--out", str(rows_file), "--budget-min", a.budget_min, "--limit", a.limit] + (["--temporary"] if a.temporary else [])
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout[-20000:])
    rows = [json.loads(x) for x in rows_file.read_text(encoding="utf-8").splitlines()] if rows_file.exists() else []
    head = [x for x in p.stdout.splitlines() if x.startswith(("LLAMA_CPP", "SERVER", "LOADED", "FATAL", "BUDGET"))]
    a.out.write_text(json.dumps({"state": a.state, "rc": p.returncode, "setup": head, "rows": rows}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
