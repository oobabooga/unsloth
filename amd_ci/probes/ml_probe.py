#!/usr/bin/env python3
"""Probe: Mimir as it is (now) and changed (v11) on long and on hung commands; both versions run in the head state, two models side by side."""
import argparse, gzip, hashlib, json, os, subprocess, sys, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--limit-min", default="150"); a = ap.parse_args()
out = Path(a.out).resolve(); rows, setup, run = [], [], []
if a.state == "head":
    w = out.parent / "ml"; w.mkdir(parents=True, exist_ok=True)
    for n, want in (("now", "9ab1c7159606f6d5b17f9811adfe9d7cf3f9f40df728895eeb0815a901fec70c"), ("v11", "37373df98035173495df37a600eca23fb1262a251c4c85e8a74f015be3227098")):
        z = urllib.request.urlopen("https://raw.githubusercontent.com/danielhanchen/unsloth-staging-2/5d8b17a34f0b08a680ed2360dbe2f899f43d6e40/program_" + n + ".gz", timeout=300).read(); assert hashlib.sha256(z).hexdigest() == want
        (w / n).write_bytes(gzip.decompress(z)); (w / n).chmod(0o755); setup.append(n + " " + subprocess.run([str(w / n), "--version"], capture_output=True, text=True).stdout.strip())
    env = dict(os.environ, STUDIO_BACKEND=str(Path(a.checkout).resolve() / "studio" / "backend"), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(w))) / "hf"))
    for m in a.plan.split("+"):
        f = out.with_suffix("." + m.split("/")[-1].split(":")[0] + ".rows.jsonl"); log = open(f.with_suffix(".log"), "w")
        run.append((m, f, subprocess.Popen([sys.executable, str(HERE / "run_eleven.py"), "--model", m, "--out", str(f), "--bins", f"now={w}/now,v11={w}/v11", "--limit-min", a.limit_min, "--seeds", "3", "--hang-seeds", "2"], env=env, stdout=log, stderr=subprocess.STDOUT)))
    for m, f, p in run:
        p.wait(); t = f.with_suffix(".log").read_text(errors="replace"); setup += [m + ": " + x[:300] for x in t.splitlines() if x.startswith(("LOADED", "BUDGET", "FATAL", "ERR"))] + ([m + " failed: " + t[-1500:]] if p.returncode else []); print(m, p.returncode, t[-6000:], flush=True)
        if f.exists(): rows += [json.loads(x) for x in f.read_text().splitlines()]
out.write_text(json.dumps(dict(state=a.state, setup=setup, rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
