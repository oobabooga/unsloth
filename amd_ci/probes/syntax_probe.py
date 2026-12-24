#!/usr/bin/env python3
"""Probe: a call has left a Python file broken: does the model repair it? Each state answers with its own tools. Observes only."""
import argparse, glob, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", required=True); ap.add_argument("--rest", default=""); ap.add_argument("--samples", default="syntax_samples.json")
    a = ap.parse_args(); os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", "")
    from compact_model_eval import pin_llama_cpp
    root = pin_llama_cpp(); server = sorted(glob.glob(os.path.join(root, "**", "llama-server"), recursive=True))[0]
    rows, rcs, setup = [], [], [f"server {server}"]
    for at, m in enumerate(a.models.split(",")):
        repo, file, key, think = m.split(":"); d = a.out.resolve().parent / f"syntax_{a.state}_{at}"
        env = dict(os.environ, PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(d))) / "hf"))
        log = a.out.resolve().with_suffix(f".log{at}.txt")
        with open(log, "w") as f:
            rcs.append(subprocess.run([sys.executable, str(HERE / "syntax_ab.py"), "--checkout", str(a.checkout.resolve()), "--server", server, "--repo", repo, "--file", file, "--key", key, "--think", think, "--samples", str(HERE / a.samples), "--out", str(d)] + a.rest.split(), env=env, stdout=f, stderr=subprocess.STDOUT).returncode)
        print(log.read_text(errors="replace")[-5000:]); setup.append(f"model {repo}/{file} think {think}")
        if (d / "rows.jsonl").exists(): rows += [dict(json.loads(l), think=think) for l in open(d / "rows.jsonl")]
    a.out.write_text(json.dumps({"state": a.state, "rc": max(rcs), "setup": setup, "runs": rows}, ensure_ascii=False), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
