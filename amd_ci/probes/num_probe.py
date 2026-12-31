#!/usr/bin/env python3
"""Probe: small repairs in long files with all, every tenth or no line numbers in file reads; all arms run in the head state, the models of a plan side by side."""
import argparse, gzip, hashlib, json, os, subprocess, sys, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--more", default=""); a = ap.parse_args()
out = Path(a.out).resolve(); rows, setup, run = [], [], []
if a.state == "head":
    w = out.parent / "nm"; w.mkdir(parents=True, exist_ok=True); z = urllib.request.urlopen("https://raw.githubusercontent.com/danielhanchen/unsloth-staging-2/5d8b17a34f0b08a680ed2360dbe2f899f43d6e40/program_now.gz", timeout=300).read(); assert hashlib.sha256(z).hexdigest() == "9ab1c7159606f6d5b17f9811adfe9d7cf3f9f40df728895eeb0815a901fec70c"
    (w / "now").write_bytes(gzip.decompress(z)); (w / "now").chmod(0o755)
    env = dict(os.environ, STUDIO_BACKEND=str(Path(a.checkout).resolve() / "studio" / "backend"), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(w))) / "hf"))
    for m in a.plan.split("+"):
        f = out.with_suffix("." + m.split("/")[-1].split(":")[0] + ".rows.jsonl"); log = open(f.with_suffix(".log"), "w")
        run.append((m, f, subprocess.Popen([sys.executable, str(HERE / "num_run.py"), "--model", m, "--out", str(f), "--mimir", str(w / "now"), *[y for x in a.more.split(",") if x for y in ("--" + x.split(":")[0], x.split(":")[1])]], env=env, stdout=log, stderr=subprocess.STDOUT)))
    for m, f, p in run:
        p.wait(); t = f.with_suffix(".log").read_text(errors="replace"); setup += [m + ": " + x[:300] for x in t.splitlines() if x.startswith(("LOADED", "BUDGET", "FATAL", "ERR"))][:20] + ([m + " failed: " + t[-1500:]] if p.returncode else []); print(m, p.returncode, t[-6000:], flush=True)
        if f.exists(): rows += [json.loads(x) for x in f.read_text().splitlines()]
    (w / "now").unlink()
out.write_text(json.dumps(dict(state=a.state, setup=setup, rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
