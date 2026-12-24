#!/usr/bin/env python3
"""Probe: does the model open an address the user gave? The two states run two sets of models with the same arms. Observes only."""
import argparse, glob, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", required=True); ap.add_argument("--sets", default="open_sets.json"); ap.add_argument("--seeds", default="2"); ap.add_argument("--slots", default="6"); ap.add_argument("--think", default="0,1"); ap.add_argument("--limit-min", default="45")
    a = ap.parse_args(); os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", "")
    from compact_model_eval import pin_llama_cpp
    root = pin_llama_cpp(); server = sorted(glob.glob(os.path.join(root, "**", "llama-server"), recursive=True))[0]
    runs, setup, worst = [], [f"server {server}"], 0
    for n, spec in enumerate(a.models.split(",")[a.state != "base"].split("+")):
        repo, file, size = spec.split(":"); d = a.out.resolve().parent / f"open_{a.state}_{n}"
        env = dict(os.environ, PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(d))) / "hf"))
        log = a.out.resolve().with_suffix(f".{n}.log.txt")
        with open(log, "w") as f:
            rc = subprocess.run([sys.executable, str(HERE / "open_ab.py"), "--server", server, "--repo", repo, "--file", file, "--size", size, "--tools", str(HERE / a.sets), "--seeds", a.seeds, "--slots", a.slots, "--think", a.think, "--limit-min", a.limit_min, "--out", str(d)], stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        worst = worst or rc; setup.append(f"model {repo}/{file}"); print(repo, file, "\n", log.read_text(errors="replace")[-6000:], flush=True)
        if (d / "rows.jsonl").exists(): runs += [dict(json.loads(l), model=file) for l in open(d / "rows.jsonl")]
    a.out.write_text(json.dumps({"state": a.state, "rc": worst, "setup": setup, "runs": runs}, ensure_ascii=False), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
