#!/usr/bin/env python3
"""Runs moe_route_worker.py per model on this checkout and records every RESULT line. Observes only."""
import argparse, json, os, subprocess, sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--models", default = "granite,glm"); ap.add_argument("--parts", default = "decode,acc,train")
    a = ap.parse_args()
    checkout = str(Path(a.checkout).resolve())
    obs = {"state": a.state, "results": [], "rc": {}}
    if a.state not in ("base", "head"):
        obs["_skipped"] = ["timing runs at base and head only"]
        a.out.write_text(json.dumps(obs), encoding = "utf-8"); return 0
    env = dict(os.environ, ZOO_TREE = checkout, UNSLOTH_IS_PRESENT = "1", SEEDS = "2")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [env.get("AMD_CI_AUDIT_SITE"), checkout, env.get("PYTHONPATH")]))
    for rnd in range(2):
        for model in a.models.split(","):
            parts = a.parts if rnd == 0 else a.parts.replace("acc,", "")
            p = subprocess.run([sys.executable, "-W", "ignore", str(Path(__file__).with_name("moe_route_worker.py")), a.state, model, parts],
                               env = env, capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 1500)
            obs["rc"][f"{model}/{rnd}"] = p.returncode
            for line in p.stdout.splitlines():
                if line.startswith("RESULT "):
                    r = json.loads(line[7:]); r["round"] = rnd; obs["results"].append(r); print(a.state, line, flush = True)
            if p.returncode: obs.setdefault("errors", []).append(p.stderr[-1500:]); print(p.stderr[-3000:], flush = True)
    a.out.parent.mkdir(parents = True, exist_ok = True)
    a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    return 0
if __name__ == "__main__":
    sys.exit(main())
