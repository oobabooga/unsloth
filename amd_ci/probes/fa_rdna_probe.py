#!/usr/bin/env python3
"""Probe: flash-attn's Triton AMD backend (Studio's pinned build) on gfx1151, with and without gfx1151 classed RDNA.

Observes only (judged by criteria/fa_rdna_timing.py). Each arm runs in its own interpreter (the backend fixes its
configs at import) via probes/fa_rdna_worker.py; arms rotate order across rounds; stock runs twice per round
(stock and stock#aa) for the A/A noise. Cells: forward at bf16 [1, S, 24, 128] for S in --tokens, and forward +
backward at --bwd-tokens. Round 0 adds accuracy against an fp32 math reference and torch SDPA bf16.

If flash_attn is not importable in this venv, installs Studio's pinned Triton AMD build first (same spec and build
env the installer uses, read from the checkout's utils/rocm_flash_attn.py).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _flash_import_ok(env) -> tuple[bool, str]:
    r = subprocess.run([sys.executable, "-c",
                        "import os; os.environ['FLASH_ATTENTION_TRITON_AMD_ENABLE']='TRUE'\n"
                        "import flash_attn, importlib.util as u\n"
                        "print(flash_attn.__file__, u.find_spec('flash_attn_2_cuda') is None)"],
                       capture_output = True, text = True, env = env, timeout = 600)
    return r.returncode == 0, (r.stdout + r.stderr)[-1500:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--rounds", type = int, default = 5)
    ap.add_argument("--tokens", default = "4096,16384")
    ap.add_argument("--bwd-tokens", default = "4096")
    ap.add_argument("--iters", type = int, default = 10)
    args = ap.parse_args()
    obs: dict = {"state": args.state, "rounds": [], "errors": []}
    out_dir = args.out.parent / f"fa_rdna_{args.state}"
    out_dir.mkdir(parents = True, exist_ok = True)

    def flush():
        args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")

    env = dict(os.environ)
    ok, msg = _flash_import_ok(env)
    obs["flash_attn_preinstalled"] = ok
    obs["flash_attn_import_msg"] = msg
    if not ok:
        sys.path.insert(0, str(args.checkout / "studio" / "backend"))
        from utils import rocm_flash_attn as rfa
        t0 = time.time()
        r1 = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
                             *rfa.FLASH_ATTN_TRITON_AMD_BUILD_DEPS], capture_output = True, text = True)
        benv = {**env, **rfa.FLASH_ATTN_TRITON_AMD_BUILD_ENV}
        r2 = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps",
                             "--no-cache-dir", rfa.FLASH_ATTN_TRITON_AMD_SPEC], capture_output = True, text = True,
                            env = benv)
        obs["flash_attn_install"] = {"spec": rfa.FLASH_ATTN_TRITON_AMD_SPEC, "rc": [r1.returncode, r2.returncode],
                                     "tail": (r1.stdout + r1.stderr + r2.stdout + r2.stderr)[-2000:],
                                     "seconds": round(time.time() - t0, 1)}
        ok, msg = _flash_import_ok(env)
        obs["flash_attn_import_msg_after"] = msg
    if not ok:
        obs["errors"].append("flash_attn not importable")
        flush()
        return 0
    flush()

    arms = ["stock", "rdna_forced", "studio", "cfg32", "stock#aa"]
    for r in range(args.rounds):
        order = arms[r % len(arms):] + arms[:r % len(arms)]
        rnd = {"round": r, "order": order, "arms": {}}
        for arm in order:
            p = out_dir / f"r{r}_{arm.replace('#', '_')}.json"
            cmd = [sys.executable, str(HERE / "fa_rdna_worker.py"), "--arm", arm, "--checkout", str(args.checkout),
                   "--out", str(p), "--tokens", args.tokens, "--bwd-tokens", args.bwd_tokens,
                   "--iters", str(args.iters)] + (["--accuracy"] if r == 0 else [])
            t0 = time.time()
            with open(out_dir / f"r{r}_{arm.replace('#', '_')}.log", "wb") as fh:
                rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, timeout = 1800).returncode
            try:
                res = json.loads(p.read_text(encoding = "utf-8"))
            except Exception as e:  # noqa: BLE001
                res = {"error": f"no worker output: {e}"}
            res["rc"] = rc
            res["wall_s"] = round(time.time() - t0, 1)
            if "error" in res:
                obs["errors"].append(f"r{r} {arm}: {res['error'][:300]}")
            rnd["arms"][arm] = res
            flush()
        obs["rounds"].append(rnd)
        flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
