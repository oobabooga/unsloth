#!/usr/bin/env python3
"""Probe: a back-to-back image client while Studio's gfx1151 int8 tile search is pending; how long each render waits.

Random weights at FLUX.3 klein's layer shapes, no model. Each repeat is a fresh process with an empty Studio home, so
every repeat searches from nothing. Observes only; judged by criteria/int8_race_wait.py.
"""
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path


def child(checkout: str) -> dict:
    sys.path.insert(0, str(Path(checkout) / "studio" / "backend")); os.chdir(sys.path[0])
    import torch
    from torch import nn
    from core.inference import (diffusion_int8_cutlass_defer as defer, diffusion_native_quant as nq,
                                diffusion_native_w8a8_rdna as rd, diffusion_rdna_int8_tile_race as race)
    torch.manual_seed(0); D = torch.device("cuda", 0); mods = []
    for n, k in ((4096, 4096), (12288, 4096), (4096, 12288)):
        lin = nn.Linear(k, n, bias = False, dtype = torch.bfloat16, device = "cuda")
        mods.append((nq.NativeWeightOnlyLinear(lin, "int8", act_int8 = True).to(D), k)); del lin
    xs = {k: torch.randn(1, 4360, k, dtype = torch.bfloat16, device = "cuda") for k in (4096, 12288)}
    head = dict(torch = torch.__version__, card = torch.cuda.get_device_name(0), arch_ok = bool(race._arch_ok(0)),
                prepare = str(rd.prepare(D)), enabled = bool(rd.enabled_for(0)), imported = race.__file__)
    waits, work, ref, same = [], [], None, True
    for i in range(80):
        t = time.perf_counter(); defer.render_begin(); w = time.perf_counter() - t
        with defer.allow(), torch.inference_mode():
            for _ in range(4): out = [m(xs[k]) for m, k in mods]
            torch.cuda.synchronize()
        if ref is None: ref = [o.clone() for o in out]
        same = same and all(torch.equal(a, b) for a, b in zip(ref, out))
        defer.render_end(); waits.append(round(w * 1000, 1)); work.append(round((time.perf_counter() - t - w) * 1000, 1))
        time.sleep(0.1); st = defer.status()
        if i > 6 and not defer.pending() and not st["running"] and i - max([j for j, x in enumerate(waits) if x > 5], default = 0) > 3: break
    r = race.report()
    return dict(head, renders = len(waits), waits_ms = waits, work_ms = work, sum_ms = round(sum(waits)), max_ms = max(waits), same = same,
                slices = defer.status().get("slices"), races = r["races"], stored = r["stored"], pending = r["pending"],
                picks = {str(k): str(v.get("pick")) for k, v in r["keys"].items()},
                errors = [str(v.get("error")) for v in r["keys"].values() if v.get("error")])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True); ap.add_argument("--repeats", type = int, default = 3); ap.add_argument("--child", action = "store_true")
    a = ap.parse_args(); co = str(Path(a.checkout).resolve()); out = Path(a.out).resolve()
    if a.child:
        out.write_text(json.dumps(child(co)), encoding = "utf-8"); return 0
    obs = {"state": a.state, "checkout": co, "runs": []}
    for i in range(a.repeats):
        part = out.with_name(f"{out.stem}.run{i}.json")
        env = {**os.environ, "UNSLOTH_STUDIO_HOME": tempfile.mkdtemp()}
        try:
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--state", a.state, "--checkout", co, "--out", str(part), "--child"],
                               env = env, capture_output = True, text = True, errors = "replace", timeout = 900)
            run = json.loads(part.read_text(encoding = "utf-8")) if part.exists() else {"error": f"exit {p.returncode}: {p.stderr[-1500:]}"}
        except subprocess.TimeoutExpired:
            run = {"error": "timeout after 900 s"}
        obs["runs"].append(run); out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
