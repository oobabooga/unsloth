#!/usr/bin/env python3
"""Probe: Mimir as it is (now) and changed (bar) on long and on hung commands; both versions run in the head state, two models side by side."""
import argparse, gzip, hashlib, json, os, subprocess, sys, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--limit-min", default="200"); a = ap.parse_args()
out = Path(a.out).resolve(); rows, setup, run = [], [], []
if a.state == "head":
    w = out.parent / "ml"; w.mkdir(parents=True, exist_ok=True)
    for n, f_, want in (("only", "mimir_new", "7f6de4943d967c305598b71726c0a7a50c7434d26ddcac951ec4becbcc0e8d1d"), ("now", "mimir_old", "c328e0f4888b7c5cdeb6dafefb3ff72b6fa28e79c69701922543cf199df84c70"), ("bar", "mimir_all", "e19c81b11c9fc02ca9b06c2577f3becba1074a08f2ea6c40450a7c330c283dbb")):
        z = urllib.request.urlopen("https://raw.githubusercontent.com/danielhanchen/unsloth-staging-2/" + ("027ac2c039ce2f45d5252d2ee38c59869da0a4f8" if n == "bar" else "f60e63bc4e47e71d45ccf4f87d668ec91d35aa99") + "/" + f_ + ".gz", timeout=300).read(); assert hashlib.sha256(z).hexdigest() == want
        (w / n).write_bytes(gzip.decompress(z)); (w / n).chmod(0o755); setup.append(n + " " + subprocess.run([str(w / n), "--version"], capture_output=True, text=True).stdout.strip())
    env = dict(os.environ, STUDIO_BACKEND=str(Path(a.checkout).resolve() / "studio" / "backend"), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(w))) / "hf"))
    for m in a.plan.split("+"):
        f = out.with_suffix("." + m.split("/")[-1].split(":")[0] + ".rows.jsonl"); log = open(f.with_suffix(".log"), "w")
        run.append((m, f, subprocess.Popen([sys.executable, str(HERE / "run_bar.py"), "--model", m, "--out", str(f), "--bins", f"now={w}/now,only={w}/only,bar={w}/bar", "--limit-min", a.limit_min, "--seeds", "3", "--hang-seeds", "2"], env=env, stdout=log, stderr=subprocess.STDOUT)))
    for m, f, p in run:
        p.wait(); t = f.with_suffix(".log").read_text(errors="replace"); setup += [m + ": " + x[:300] for x in t.splitlines() if x.startswith(("LOADED", "BUDGET", "FATAL", "ERR"))] + ([m + " failed: " + t[-1500:]] if p.returncode else []); print(m, p.returncode, t[-6000:], flush=True)
        if f.exists(): rows += [json.loads(x) for x in f.read_text().splitlines()]
out.write_text(json.dumps(dict(state=a.state, setup=setup, rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
