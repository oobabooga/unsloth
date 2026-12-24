#!/usr/bin/env python3
"""Probe: how a tool call cut by the window should go on, raw llama-server. The two states run two models with the same arms. Observes only."""
import argparse, glob, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", required=True); ap.add_argument("--slots", default="6"); ap.add_argument("--n", default="12"); ap.add_argument("--sizes", default="16,28"); ap.add_argument("--windows", default="4096"); ap.add_argument("--arms", default="chat,tail,headtail,outline,append"); ap.add_argument("--limit-min", default="95"); ap.add_argument("--seed", default="0")
    a = ap.parse_args(); os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", "")
    from compact_model_eval import pin_llama_cpp
    root = pin_llama_cpp(); server = sorted(glob.glob(os.path.join(root, "**", "llama-server"), recursive=True))[0]
    repo, file = a.models.split(",")[a.state != "base"].split(":"); d = a.out.resolve().parent / f"calls_{a.state}"
    env = dict(os.environ, PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(d))) / "hf"))
    log = a.out.resolve().with_suffix(".log.txt")
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, str(HERE / "cut_call_ab.py"), "--server", server, "--repo", repo, "--file", file, "--tools", str(HERE / "tool_word_sets.json"), "--n", a.n, "--sizes", a.sizes, "--windows", a.windows, "--arms", a.arms, "--slots", a.slots, "--limit-min", a.limit_min, "--seed", a.seed, "--port", "0", "--out", str(d)], env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    print(log.read_text(errors="replace")[-9000:])
    rows = [json.loads(l) for l in open(d / "rows.jsonl")] if (d / "rows.jsonl").exists() else []
    a.out.write_text(json.dumps({"state": a.state, "rc": rc, "setup": [f"server {server}", f"model {repo}/{file}"], "runs": rows}, ensure_ascii=False), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
