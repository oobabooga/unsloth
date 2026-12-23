#!/usr/bin/env python3
"""Probe: how a thought cut by the window should go on, raw llama-server. The two states run two shards of the same arms. Observes only."""
import argparse, glob, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--windows", default="4096"); ap.add_argument("--arms", default="close,note,notebig,resume,headtail,handoff")
    ap.add_argument("--n", default="48"); ap.add_argument("--part", type=int, default=0); ap.add_argument("--parts", type=int, default=3); ap.add_argument("--limit-min", default="95"); ap.add_argument("--slots", default="8"); ap.add_argument("--full", default="")
    a = ap.parse_args(); os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", "")
    from compact_model_eval import pin_llama_cpp
    root = pin_llama_cpp(); server = sorted(glob.glob(os.path.join(root, "**", "llama-server"), recursive=True))[0]
    shard = 2 * a.part + (a.state != "base"); d = a.out.resolve().parent / f"thought_{a.state}"
    env = dict(os.environ, PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(d))) / "hf"))
    log = a.out.resolve().with_suffix(".log.txt")
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, str(HERE / "cut_thought_ab.py"), "--problems", str(HERE / "thought_problems.json"), "--server", server, "--repo", a.repo, "--file", a.file, "--n", a.n, "--shard", f"{shard}/{2*a.parts}",
                             "--windows", a.windows, "--arms", a.arms, "--limit-min", a.limit_min, "--slots", a.slots, "--gpus", "1", "--out", str(d)] + (["--full", str(HERE / a.full)] if a.full else []), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    print(log.read_text(errors="replace")[-9000:])
    rows = [json.loads(l) for l in open(d / "rows.jsonl")] if (d / "rows.jsonl").exists() else []
    a.out.write_text(json.dumps({"state": a.state, "rc": rc, "setup": [f"server {server}"], "runs": rows}, ensure_ascii=False), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
