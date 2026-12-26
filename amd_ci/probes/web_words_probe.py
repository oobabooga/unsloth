#!/usr/bin/env python3
"""Probe: descriptions of web_search over many families. The two states run two halves of the models with the same arms. Observes only."""
import argparse, glob, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", required=True); ap.add_argument("--seeds", default="6"); ap.add_argument("--arms", default=""); ap.add_argument("--sets", default="two,all"); ap.add_argument("--think", default="0"); ap.add_argument("--cases", default="pick"); ap.add_argument("--first-seed", default="1")
    a = ap.parse_args(); os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", "")
    from compact_model_eval import pin_llama_cpp
    server = sorted(glob.glob(os.path.join(pin_llama_cpp(), "**", "llama-server"), recursive=True))[0]; models = a.models.split(","); half = models[::2] if a.state == "base" else models[1::2]
    env = dict(os.environ, PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(a.out.resolve().parent))) / "hf")); rows_file = a.out.resolve().with_suffix(".rows.jsonl")
    p = subprocess.run([sys.executable, str(HERE / "web_words_ab.py"), "--server", server, "--models", ",".join(half), "--out", str(rows_file), "--seeds", a.seeds, "--arms", a.arms, "--sets", a.sets, "--think", a.think, "--cases", a.cases, "--first-seed", a.first_seed], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout[-12000:]); rows = [json.loads(l) for l in open(rows_file)] if rows_file.exists() else []
    a.out.write_text(json.dumps({"state": a.state, "rc": p.returncode, "rows": rows}, ensure_ascii=False), encoding="utf-8"); return 0
if __name__ == "__main__": sys.exit(main())
