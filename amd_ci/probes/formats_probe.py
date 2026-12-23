#!/usr/bin/env python3
"""Probe: does llama-server carry on a half-written call in every model family's own format? Each state runs half of the models. Observes only."""
import argparse, glob, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); a = ap.parse_args()
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", "")
    from compact_model_eval import pin_llama_cpp
    root = pin_llama_cpp(); server = sorted(glob.glob(os.path.join(root, "**", "llama-server"), recursive=True))[0]
    models = (HERE / "models.txt").read_text().strip().split(",")[a.state != "base"::2]; d = a.out.resolve().parent / f"formats_{a.state}"; d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(d))) / "hf")); log = a.out.resolve().with_suffix(".log.txt")
    with open(log, "w") as f: rc = subprocess.run([sys.executable, str(HERE / "continue_formats.py"), "--server", server, "--models", ",".join(models), "--tools", str(HERE / "tool_word_sets.json"), "--ngl", "99", "--out", str(d / "formats.jsonl")], env=env, stdout=f, stderr=subprocess.STDOUT, cwd=d).returncode
    print(log.read_text(errors="replace")[-12000:])
    rows = [json.loads(l) for l in open(d / "formats.jsonl")] if (d / "formats.jsonl").exists() else []
    a.out.write_text(json.dumps({"state": a.state, "rc": rc, "runs": rows}, ensure_ascii=False), encoding="utf-8"); return 0
if __name__ == "__main__": sys.exit(main())
