#!/usr/bin/env python3
"""Probe: small jobs in a Mimir that cannot run commands, by version of the terminal plugin; two models side by side."""
import argparse, gzip, hashlib, io, json, os, subprocess, sys, tarfile, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent; RAW = "https://raw.githubusercontent.com/danielhanchen/unsloth-staging-2/"
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--limit-min", default="150"); a = ap.parse_args()
out = Path(a.out).resolve(); rows, setup, run = [], [], []
def get(path, want): z = urllib.request.urlopen(RAW + path, timeout=300).read(); assert hashlib.sha256(z).hexdigest() == want, path; return z
if a.state == "head":
    w = out.parent / "nt"; w.mkdir(parents=True, exist_ok=True)
    (w / "now").write_bytes(gzip.decompress(get("5d8b17a34f0b08a680ed2360dbe2f899f43d6e40/program_now.gz", "9ab1c7159606f6d5b17f9811adfe9d7cf3f9f40df728895eeb0815a901fec70c"))); (w / "now").chmod(0o755)
    tarfile.open(fileobj=io.BytesIO(get("1a55f30fcb2f009f9c34fd5245734ae2bd86eb90/note_plug.tgz", "f2dc49cf5a852250a23d398611599d998bd6f86e1177f93e55c8ef0dc9cb17e1"))).extractall(w, filter="data"); setup.append(subprocess.run([str(w / "now"), "--version"], capture_output=True, text=True).stdout.strip())
    env = dict(os.environ, STUDIO_BACKEND=str(Path(a.checkout).resolve() / "studio" / "backend"), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(w))) / "hf"))
    for m in a.plan.split("+"):
        f = out.with_suffix("." + m.split("/")[-1].split(":")[0] + ".rows.jsonl"); log = open(f.with_suffix(".log"), "w")
        run.append((m, f, subprocess.Popen([sys.executable, str(HERE / "run_note.py"), "--model", m, "--out", str(f), "--mimir", str(w / "now"), "--plug", str(w / "plug"), "--limit-min", a.limit_min], env=env, stdout=log, stderr=subprocess.STDOUT)))
    for m, f, p in run:
        p.wait(); t = f.with_suffix(".log").read_text(errors="replace"); setup += [m + ": " + x[:300] for x in t.splitlines() if x.startswith(("LOADED", "BUDGET", "FATAL", "ERR", "INSTALL"))] + ([m + " failed: " + t[-1500:]] if p.returncode else []); print(m, p.returncode, t[-9000:], flush=True)
        if f.exists(): rows += [json.loads(x) for x in f.read_text().splitlines()]
for r in rows: r["kind"] = r["task"]
out.write_text(json.dumps(dict(state=a.state, setup=setup, rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
