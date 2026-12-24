#!/usr/bin/env python3
"""Probe: expert LoRA adapters created in bf16 against float32 (A/A/B), and 4-bit against 8-bit AdamW, small MoEs. The base state only
answers that it started; everything runs at the head. Observes only."""
import argparse, json, os, shutil, subprocess, sys, tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent / "aab"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable)
    a, _ = ap.parse_known_args()
    out = a.out.resolve(); obs = {"state": a.state, "checkout": a.checkout}
    if a.state == "head":
        work = out.parent / "aab"; shutil.rmtree(work, ignore_errors = True); work.mkdir(parents = True)
        if subprocess.run([a.python, "-c", "import datasets, bitsandbytes, trl, peft"], capture_output = True).returncode:
            p = subprocess.run([a.python, "-m", "pip", "install", "-q", "datasets", "bitsandbytes", "trl", "peft"], capture_output = True, text = True); obs["pip"] = [p.returncode, p.stderr[-600:]]
        with tarfile.open(work / "pack.txz", "w:xz") as t:
            for n in ("arm.py", "room.diff"): t.add(HERE / n, n)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "UNSLOTH_DISABLE_STATISTICS": "1"}; env.pop("UNSLOTH_IS_PRESENT", None); env.pop("PYTHONPATH", None)
        with open(out.parent / "aab.log", "wb") as f:
            try: obs["rc"] = subprocess.run([a.python, str(HERE / "aab.py"), str(work / "pack.txz")], cwd = work, env = env, stdout = f, stderr = subprocess.STDOUT, timeout = 9000).returncode
            except subprocess.TimeoutExpired: obs["rc"] = "timeout"
        log = (out.parent / "aab.log").read_text(encoding = "utf-8", errors = "replace")
        obs["lines"] = [l[:3000] for l in log.splitlines() if l.startswith(("tiny ", "olmoe ", "COMPARE", "OPT ", "FAILED"))]; obs["log_tail"] = log[-6000:]
        for n in ("tree", "k"): shutil.rmtree(work / n, ignore_errors = True)
        for q in work.glob("*.pt"): q.unlink()
    out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")


if __name__ == "__main__":
    main()
