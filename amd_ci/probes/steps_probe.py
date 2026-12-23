#!/usr/bin/env python3
"""Probe: does a model go on with the right step after a compaction? Six ways to show the older steps. The two states run two models with the same arms. Observes only."""
import argparse, glob, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", required=True); ap.add_argument("--sets", default="tool_word_sets3.json"); ap.add_argument("--arms", default=""); ap.add_argument("--seeds", default="3"); ap.add_argument("--slots", default="6"); ap.add_argument("--limit-min", default="95"); ap.add_argument("--think", default="0")
    a = ap.parse_args(); os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", "")
    from compact_model_eval import pin_llama_cpp
    root = pin_llama_cpp(); server = sorted(glob.glob(os.path.join(root, "**", "llama-server"), recursive=True))[0]
    repo, file = a.models.split(",")[a.state != "base"].split(":"); d = a.out.resolve().parent / f"steps_{a.state}"
    env = dict(os.environ, PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(d))) / "hf"))
    log = a.out.resolve().with_suffix(".log.txt")
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, str(HERE / "steps_ab.py"), "--server", server, "--repo", repo, "--file", file, "--tools", str(HERE / a.sets), "--seeds", a.seeds, "--arms", a.arms, "--slots", a.slots, "--limit-min", a.limit_min, "--think", a.think.split(";")[min(a.state != "base", len(a.think.split(";")) - 1)], "--out", str(d)], env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    print(log.read_text(errors="replace")[-9000:])
    rows = [json.loads(l) for l in open(d / "rows.jsonl")] if (d / "rows.jsonl").exists() else []
    a.out.write_text(json.dumps({"state": a.state, "rc": rc, "setup": [f"server {server}", f"model {repo}/{file}"], "runs": rows}, ensure_ascii=False), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
