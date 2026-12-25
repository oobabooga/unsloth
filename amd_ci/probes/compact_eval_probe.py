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
    ap.add_argument("--repo", required=True); ap.add_argument("--file", default=""); ap.add_argument("--engine", default="gguf", choices=("gguf", "hf"))
    ap.add_argument("--ctx", default="4096,8192"); ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--tasks", default="six_facts,one_fact_after_chat,six_sites"); ap.add_argument("--think", default="0"); ap.add_argument("--temporary", action="store_true"); ap.add_argument("--all-tools", action="store_true"); ap.add_argument("--limit", default="300"); ap.add_argument("--budget-min", default="75"); ap.add_argument("--handoff", type=int, default=0); ap.add_argument("--head-env", default=""); ap.add_argument("--base-env", default="")
    ap.add_argument("--base-diff", default="", help="file next to this one: the base state is the old tree plus this")
    a = ap.parse_args()
    if a.base_diff and a.state == "base":
        subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / a.base_diff)], cwd=a.checkout, check=True)
        print("BASE DIFF", subprocess.run(["git", "diff", "--stat"], cwd=a.checkout, capture_output=True, text=True).stdout, flush=True)
    backend = a.checkout.resolve() / "studio" / "backend"
    rows_file = a.out.resolve().with_suffix(".rows.jsonl")
    home = a.out.resolve().parent / f"evalhome_{a.state}"
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, STUDIO_BACKEND=str(backend), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""),
               RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1")
    env.update(x.split("=", 1) for x in (a.head_env if a.state == "head" else a.base_env).split(",") if x)
    env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    notes = a.out.resolve().with_suffix(".handoffs.jsonl")
    if a.handoff:
        # A model-written handoff at EVERY reset, up to that many tokens, on both states.
        def swap(path, old, new):
            text = path.read_text(encoding="utf-8")
            assert text.count(old) == 1, (path.name, old, text.count(old))
            path.write_text(text.replace(old, new), encoding="utf-8")
        inf = backend / "core" / "inference"
        swap(inf / "llama_cpp.py", "                        _handoff_enabled = False\n", "")
        swap(inf / "warm_handoff.py", "_LIMIT = 192", f"_LIMIT = {a.handoff}")
        swap(inf / "warm_handoff.py", "        text = _collect(backend, request, cancel, usage)\n", "        text = _collect(backend, request, cancel, usage)\n        import os as _os\n        with open(_os.environ['HANDOFF_NOTES'], 'a', encoding='utf-8') as _f: _f.write(json.dumps([time.time(), usage, text]) + '\\n')\n")
        env.update(UNSLOTH_WARM_HANDOFF="1", HANDOFF_NOTES=str(notes))
    cmd = [sys.executable, str(HERE / "compact_model_eval.py"), "--arm", a.state, "--repo", a.repo, "--file", a.file, "--ctx", a.ctx,
           "--seeds", a.seeds, "--tasks", a.tasks, "--think", a.think, "--out", str(rows_file), "--budget-min", a.budget_min, "--limit", a.limit] + (["--temporary"] if a.temporary else []) + (["--all-tools"] if a.all_tools else [])
    if a.engine == "hf":
        cmd = [sys.executable, str(HERE / "native_model_eval.py"), "--kind", "hf", "--arm", a.state, "--repo", a.repo, "--ctx", a.ctx, "--seeds", a.seeds, "--tasks", a.tasks, "--out", str(rows_file), "--budget-min", a.budget_min, "--limit", a.limit] + (["--temporary"] if a.temporary else [])
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout[-20000:])
    rows = [json.loads(x) for x in rows_file.read_text(encoding="utf-8").splitlines()] if rows_file.exists() else []
    head = [x for x in p.stdout.splitlines() if x.startswith(("TOOLS", "LLAMA_CPP", "SERVER", "LOADED", "FATAL", "BUDGET"))]
    a.out.write_text(json.dumps({"state": a.state, "rc": p.returncode, "setup": head, "rows": rows, "handoffs": [json.loads(x) for x in notes.read_text(encoding="utf-8").splitlines()] if notes.exists() else []}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
