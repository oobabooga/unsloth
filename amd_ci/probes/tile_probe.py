#!/usr/bin/env python3
"""Tiled VAE decode: base build against shared normalisation, engine only (probes/tile/ab.py)."""
import argparse, json, os, subprocess, sys
from pathlib import Path
p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]; a, _ = p.parse_known_args(); out = Path(a.out).resolve(); share = Path(os.environ.get("RUNNER_TEMP", "/tmp")).resolve() / "tile"; share.mkdir(parents=True, exist_ok=True); keep = share / "result.json"
if a.state != "base": out.write_text(keep.read_text() if keep.exists() else json.dumps({"runs": []})); sys.exit(0)
art = out.parent / "tile"; env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}; env.update(W=str(share / "work"), ART=str(art))
rc = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve().parent / "tile/ab.py")], env=env).returncode; f = art / "ab.json"; c = art / "cmp.txt"
r = json.dumps({"rc": rc, "runs": json.loads(f.read_text()) if f.exists() else [], "cmp": c.read_text() if c.exists() else ""}); keep.write_text(r); out.write_text(r)
