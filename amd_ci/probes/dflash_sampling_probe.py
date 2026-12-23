#!/usr/bin/env python3
"""Probe: Muse Glimmer + DFlash2 on this AMD GPU with the drafter flags Studio emits at this state.
dflash_flags.json holds both trees' own _build_speculative_flags output (real llama-server caps, real drafter header).
Observes only; criteria/dflash_sampling.py judges. JSON goes to --out."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dflash_ab as ab  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--rounds", type = int, default = 2)
    ap.add_argument("--n", type = int, default = 224)
    a = ap.parse_args()
    flags = json.loads((Path(__file__).resolve().parent / "dflash_flags.json").read_text(encoding = "utf-8"))
    obs: dict = {"state": a.state, "backends": {}}
    if a.state not in flags:
        obs["_skipped"] = ["timing"]
        a.out.write_text(json.dumps(obs), encoding = "utf-8")
        return 0
    src = (a.checkout / "studio/backend/core/inference/llama_cpp.py").read_text(encoding = "utf-8")
    obs["tree_has_change"] = "_dflash_samples_its_drafts" in src
    cache = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or a.out.parent) / "dflash_cache"
    model, draft = ab.fetch(ab.HF + ab.MODEL, cache / ab.MODEL), ab.fetch(ab.HF + ab.DRAFT, cache / ab.DRAFT)
    for asset, spec in flags[a.state].items():
        res: dict = {"spec": spec, "rounds": []}
        obs["backends"][asset] = res
        try:
            exe = ab.bundle(asset, cache)
            for r in range(a.rounds):
                rows, info = ab.run_arm(exe, model, draft, spec, 16384, a.out.parent / f"{a.state}_{asset}_{r}.log", (11, 12), a.n,
                                        repeat = r == 0)
                res["rounds"].append({"tok_s": round(ab.tps(rows), 2), "per_check": round(ab.per_check(rows), 3), **info,
                                      "kinds": {k: round(ab.tps([x for x in rows if x["kind"] == k]), 1) for k in {x["kind"] for x in rows}},
                                      "tools_ok": sum("get_weather" in x["text"] for x in rows if x["kind"] == "tools")})
                print(a.state, asset, json.dumps(res["rounds"][-1]), flush = True)
            zero, _ = ab.run_arm(exe, model, draft, spec, 16384, a.out.parent / f"{a.state}_{asset}_t0.log", (11,), 96, temp = 0.0)
            res["t0"] = [z["text"] for z in zero]
        except (SystemExit, Exception) as e:  # noqa: BLE001
            res["error"] = repr(e)[:400]
        a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
