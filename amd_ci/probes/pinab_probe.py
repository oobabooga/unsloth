#!/usr/bin/env python3
"""Studio's old sd.cpp pin against the new one on gfx1151 Vulkan (probes/pinab/pinab.py). The base state runs everything (A B B A inside); head only repeats its result."""
import argparse, json, os, subprocess, sys
from pathlib import Path
p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]; p.add_argument("--cells", default=""); p.add_argument("--set", default=""); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); share = Path(os.environ.get("RUNNER_TEMP", "/tmp")).resolve() / "pinab"; share.mkdir(parents=True, exist_ok=True); keep = share / "result.json"
if a.state != "base" and keep.exists(): out.write_text(keep.read_text()); sys.exit(0)
if a.state != "base": out.write_text(json.dumps({"runs": [], "error": "base state left no result"})); sys.exit(0)
cfgs = json.loads((Path(__file__).resolve().parent / "pinab/config.json").read_text()); r = {"rc": [], "runs": [], "psnr": {}}
for cfg in cfgs:
    name = cfg.pop("NAME"); art = out.parent / "pinab" / name
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}; env.update(cfg, W=str(share / "work"), ART=str(art), PYTHONUTF8="1")
    r["rc"].append(subprocess.run([sys.executable, "-u", str(Path(__file__).resolve().parent / "pinab/pinab.py"), "run"], env=env).returncode)
    f = art / "results.jsonl"; r["runs"] += [dict(json.loads(x), cell=name + "_" + json.loads(x)["cell"]) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []
    r["psnr"][name] = (art / "psnr.json").read_text() if (art / "psnr.json").exists() else None
    keep.write_text(json.dumps(r)); out.write_text(json.dumps(r))
