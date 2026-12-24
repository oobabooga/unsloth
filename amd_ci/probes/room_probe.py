#!/usr/bin/env python3
"""Studio's image engine on a card with little memory: main against main + the change (probes/room/room.py, real Studio backend)."""
import argparse, json, os, subprocess, sys
from pathlib import Path
p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]; a, _ = p.parse_known_args()
out = Path(a.out).resolve(); share = Path(os.environ.get("RUNNER_TEMP", "/tmp")).resolve() / "room"; share.mkdir(parents=True, exist_ok=True); keep = share / "result.json"
if a.state != "base": out.write_text(keep.read_text() if keep.exists() else json.dumps({"runs": [], "error": "base state left no result"})); sys.exit(0)
art = out.parent / "room"; env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
PLAN = "A:klein:c512a;O:klein:c512a;O:klein:p1024a;A:klein:p1024a"
env.update(ACC="vulkan", W=str(share / "work"), ROOM_OUT=str(art), PYTHONUTF8="1", ROOM_BUDGET_MIN="165", PLAN=PLAN, BASE_SHA="4904c7029be3b5a4588c8243525700b8549610ef", ENG="https://github.com/danielhanchen/sd-cpp-staging/releases/download/pinb-bins/eng_vk.tar.gz")
rc = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve().parent / "room/room.py"), "drive"], env=env).returncode; f = art / "results.json"
r = json.dumps({"rc": rc, "runs": json.loads(f.read_text()) if f.exists() else []}); keep.write_text(r); out.write_text(r)
