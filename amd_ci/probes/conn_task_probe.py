#!/usr/bin/env python3
"""Probe: bug fixing over a Custom connection to a llama-server with a real GGUF, on THIS checkout's Studio, scored by hidden checks. Observes only."""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--ctx", default="16384"); ap.add_argument("--limit", default="600"); ap.add_argument("--seeds", default="1,2,3"); ap.add_argument("--tasks", default="fix_words,fix_grids,fix_ledger")
    a = ap.parse_args(); arm = "main" if a.state == "base" else "branch"; res = a.out.resolve().with_suffix(f".{arm}.json"); home = a.out.resolve().parent / f"home_{arm}"; home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, STUDIO_BACKEND=str(a.checkout.resolve() / "studio" / "backend"), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), PYTHONUNBUFFERED="1")
    env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    with open(str(res) + ".log", "w") as log: rc = subprocess.run([sys.executable, str(HERE / "conn_task.py"), "--arm", arm, "--tasks", a.tasks, "--seeds", a.seeds, "--repo", a.repo, "--file", a.file, "--ctx", a.ctx, "--limit", a.limit, "--out", str(res)], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    text = Path(str(res) + ".log").read_text(errors="replace"); keep = [l[:600] for l in text.splitlines() if l.startswith(("LLAMA_CPP", "TREE", "LOADED", "RUN"))]; print("\n".join(keep if res.exists() else keep + [text[-4000:]]), flush=True)
    runs = json.loads(res.read_text())["runs"] if res.exists() else []
    a.out.write_text(json.dumps({"state": a.state, "rc": rc, "setup": [l[:300] for l in keep if l.startswith(("TREE", "LOADED"))], "runs": runs}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
