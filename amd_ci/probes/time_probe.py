"""Probe: time of holds_an_answer by stored parts; one process, no model."""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); out = Path(a.out).resolve(); rows, setup = [], []
if a.state == "head":
    home = out.parent / "timehome"; home.mkdir(parents=True, exist_ok=True); env = dict(os.environ, UNSLOTH_STUDIO_HOME=str(home), J_TREE=str(Path(a.checkout).resolve()), RAG_ARCHIVE_EMBED_MAX_CHUNKS="0", RAG_EMBED_DEVICE="cpu", PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    p = subprocess.run([sys.executable, str(HERE / "rule_time.py")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"); print(p.stdout[-6000:], flush=True); rows = [x for x in p.stdout.splitlines() if x.startswith("TIME")]; setup = [p.stdout[-3000:]]
out.write_text(json.dumps(dict(state=a.state, setup=setup, rows=rows), indent=1))
