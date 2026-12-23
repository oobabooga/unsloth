#!/usr/bin/env python3
"""Probe: one open-ended writing request on THIS checkout with a real transformers model. Observes only."""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repo", required=True); ap.add_argument("--kind", default="hf"); ap.add_argument("--ctx", default="4096"); ap.add_argument("--seeds", default="1"); ap.add_argument("--limit", default="1800"); ap.add_argument("--think", default="1")
    a = ap.parse_args(); res = a.out.resolve().with_suffix(".rows.jsonl"); home = a.out.resolve().parent / f"writehome_{a.state}"; home.mkdir(parents=True, exist_ok=True)
    if a.state == "base":  # both arms are local branches: base = main + the branch as it was before
        subprocess.run(["git", "apply", str(HERE.parent / "patches" / "nat6_base.diff")], cwd=a.checkout, check=True)
        print("BASE PATCHED", subprocess.run(["git", "diff", "--shortstat"], cwd=a.checkout, capture_output=True, text=True).stdout)
    env = dict(os.environ, STUDIO_BACKEND=str(a.checkout.resolve() / "studio" / "backend"), EVAL_STUDIO_HOME=str(home), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1")
    env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    log = Path(str(res) + ".log")
    with open(log, "w") as f: rc = subprocess.run([sys.executable, str(HERE / "native_write.py"), "--arm", a.state, "--repo", a.repo, "--kind", a.kind, "--ctx", a.ctx, "--seeds", a.seeds, "--limit", a.limit, "--think", a.think, "--out", str(res)], env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    text = log.read_text(errors="replace"); print(text[-9000:])
    rows = [json.loads(x) for x in res.read_text(encoding="utf-8").splitlines()] if res.exists() else []
    a.out.write_text(json.dumps({"state": a.state, "rc": rc, "setup": [x[:400] for x in text.splitlines() if x.startswith(("SERVER", "TOOLS", "LOADED", "FATAL", "REPLY", "ROW"))], "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
