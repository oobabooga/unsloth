#!/usr/bin/env python3
"""Probe: questions about real meetings on THIS checkout in a small window."""
import argparse, json, os, subprocess, sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ctx", default="8192"); ap.add_argument("--ceiling", default=""); ap.add_argument("--head-env", default=""); ap.add_argument("--base-env", default="")
    a, rest = ap.parse_known_args()
    home = a.out.resolve().parent / f"evalhome_{a.state}"; home.mkdir(parents=True, exist_ok=True); rows_file = a.out.resolve().with_suffix(".rows.jsonl")
    env = dict(os.environ, **dict(x.split("=", 1) for x in (a.head_env if a.state == "head" else a.base_env).split(",") if x), STUDIO_BACKEND=str(a.checkout.resolve() / "studio" / "backend"), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""),
               RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1")
    env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    ctx = a.ctx + ("," + a.ceiling if a.ceiling and a.state == "base" else "")
    p = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "meet_eval.py"), "--arm", a.state, "--ctx", ctx, "--out", str(rows_file), *rest], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout[-20000:])
    rows = [json.loads(x) for x in rows_file.read_text(encoding="utf-8").splitlines()] if rows_file.exists() else []
    setup = [x[:300] for x in p.stdout.splitlines() if x.startswith(("LLAMA_CPP", "LOADED", "FATAL", "BUDGET"))]
    a.out.write_text(json.dumps({"state": a.state, "rc": p.returncode, "setup": setup, "rows": rows, "tail": "" if rows else p.stdout[-3000:]}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
