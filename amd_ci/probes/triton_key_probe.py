#!/usr/bin/env python3
"""Probe: who builds Triton's key, the Images page's checks or the load's INT8 attention check, on the real card."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_CHILD = r'''
import functools, json, logging, os, sys, threading, time
sys.path.insert(0, sys.argv[1])
wait, mode, dst = float(sys.argv[2]), sys.argv[3], sys.argv[4]
out = {"wait": wait, "mode": mode, "built_by": []}
logs = []
class H(logging.Handler):
    def emit(self, r):
        logs.append(r.getMessage()[:300])
log = logging.getLogger("probe"); log.setLevel(logging.DEBUG); log.addHandler(H())
try:
    import torch
    out["hip"] = getattr(torch.version, "hip", None); out["cuda"] = torch.cuda.is_available()
    out["torch"] = torch.__version__
    if out["cuda"]:
        out["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    try:
        import triton.runtime.cache as tc
        import triton
        out["triton"] = triton.__version__
        real = tc.triton_key.__wrapped__
        def build():
            t = time.perf_counter()
            k = real()
            out["built_by"].append([threading.current_thread().name, round(time.perf_counter() - t, 3)])
            return k
        tc.triton_key = functools.lru_cache()(build)
    except Exception as e:
        out["triton"] = None; out["triton_error"] = repr(e)[:200]
    from core.inference import page_checks_ahead as ahead, diffusion_bg_compile as bg
    from core.inference import diffusion_int8_attention as I8
    out["has_start"] = hasattr(bg, "start_triton_key")
    t = time.perf_counter()
    if mode == "page":
        out["finish"] = bool(ahead.start_checks(log))
    elif mode == "key":
        from core.inference.diffusion_native_w8a8_rdna import load_card_libraries
        load_card_libraries()
        if out["has_start"]:
            out["started"] = bg.start_triton_key(log); out["again"] = bg.start_triton_key(log)
    out["start_s"] = round(time.perf_counter() - t, 3)
    time.sleep(wait)
    out["built_before_load"] = [n for n, _ in out["built_by"]]
    if out["cuda"]:
        out["impl"] = I8.implementation(0, 128)
        t = time.perf_counter()
        v = I8.verdict(torch.device("cuda", 0), torch.bfloat16, 24, 128)
        out["verdict_s"] = round(time.perf_counter() - t, 3)
        out["verdict"] = {k: v.get(k) for k in ("ok", "impl", "cos", "rel_l1", "error")}
    time.sleep(1)
except BaseException as e:
    import traceback
    out["error"] = traceback.format_exc()[-1200:]
out["logs"] = logs[-25:]
with open(dst, "w", encoding="utf-8") as f:
    json.dump(out, f, default=str)
'''

ARMS = [("warm", 0.0, "none"), ("key_page_5s", 5.0, "key"), ("key_load_at_once", 0.0, "key"),
        ("page_8s", 8.0, "page"), ("page_load_at_once", 0.0, "page"), ("no_page", 0.0, "none")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--subdir", default = "studio/backend")
    ap.add_argument("--repeats", type = int, default = 3)
    args = ap.parse_args()
    backend = (args.checkout / args.subdir).resolve()
    obs: dict = {"state": args.state, "arms": {}}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors = True) as td:
        for arm, wait, mode in ARMS:
            runs = []
            for i in range(1 if arm == "warm" else args.repeats):
                dst, home = Path(td) / f"{arm}.{i}.json", Path(td) / f"home_{arm}_{i}"
                home.mkdir()
                env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(home), "PYTHONUTF8": "1",
                       "TRITON_CACHE_DIR": str(Path(td) / "triton")}
                try:
                    r = subprocess.run([sys.executable, "-c", _CHILD, str(backend), str(wait), mode, str(dst)],
                                       cwd = backend, env = env, capture_output = True, text = True,
                                       encoding = "utf-8", errors = "replace", timeout = 600)
                    row = json.loads(dst.read_text(encoding = "utf-8")) if dst.exists() else {"error": "no result"}
                    row["rc"] = r.returncode
                    if r.returncode or "error" in row:
                        row["stderr"] = r.stderr[-1500:]
                except subprocess.TimeoutExpired:
                    row = {"error": "timeout", "rc": None}
                runs.append(row)
            obs["arms"][arm] = runs
    args.out.parent.mkdir(parents = True, exist_ok = True)
    args.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
