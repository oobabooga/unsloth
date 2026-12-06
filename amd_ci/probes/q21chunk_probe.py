#!/usr/bin/env python3
"""Probe: Qwen-Image-2.1 ROCm query chunking vs the INT8 attention route on gfx1151 (ledger I-c8c78e20).
Observes only; criteria/q21chunk.py judges. Writes JSON to --out, never stdout.

Base state: recorded and skipped (the head state runs every arm; its sibling ``base`` checkout is the base tree).
Head state, per resolution (default 1024, 1536, 2048), one fresh process per arm (q21chunk/arm.py), ABBA:
  B1 H1 H2 B2   B = base tree, H = head tree; Qwen/Qwen-Image-2.1-Turbo, INT8 attention switch unset (Auto),
                speed_mode eager, UNSLOTH_DIFFUSION_ROCM_COMPILE=0; --prompts timed renders after --warmup.
Each arm records per render wall time, peak allocated / reserved memory, and the INT8 route's call outcomes
(ROUTE_STATS deltas: "int8" vs "short" ...). Then q21chunk/score.py: LPIPS / PSNR of H1, H2, B2 vs B1 per index.

No token or secret is read or passed: children drop every *TOKEN* / *SECRET* / *PASSWORD* / *API_KEY* variable and
the model fetch is token=False.

  python q21chunk_probe.py --state head --checkout states/head --out obs_head.json [--res 1536] [--arms B1,H1]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
K = HERE / "q21chunk"
REPO = "Qwen/Qwen-Image-2.1-Turbo"
SECRET = ("TOKEN", "SECRET", "PASSWORD", "API_KEY")
KEEP = ("proc_load", "proc_end", "proc_dropped", "shapes", "i8_log", "flags_load", "flags_end",
        "dispatch_status_load", "dispatch_status", "int8_status_load", "int8_status")


def child_env(extra = None, hf_home = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in SECRET) and k != "PYTHONPATH"}
    env.update({"PYTHONUNBUFFERED": "1", "UNSLOTH_DISABLE_AUTO_UPDATES": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                "HF_HUB_ETAG_TIMEOUT": "60", "HF_HUB_DOWNLOAD_TIMEOUT": "120", "PYTHONIOENCODING": "utf-8",
                "UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_LOAD": "1", "UNSLOTH_DIFFUSION_ROCM_COMPILE": "0"})
    env.pop("UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL", None)
    env.pop("UNSLOTH_QWEN_IMAGE_ROCM_QUERY_CHUNKING", None)
    env.pop("UNSLOTH_QWEN_IMAGE_ROCM_INT8_FULL_QUERY", None)
    if hf_home is not None:
        env["HF_HOME"] = str(hf_home)
    env.update(extra or {})
    return env


def run_child(cmd, log: Path, env, timeout, cwd = None):
    t = time.time()
    with open(log, "a", encoding = "utf-8") as fh:
        fh.write(f"\n=== {' '.join(map(str, cmd))}\n")
        fh.flush()
        try:
            rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, timeout = timeout,
                                cwd = cwd).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return rc, round(time.time() - t, 1)


def fetch(hf_home: Path, log: Path) -> dict:
    code = ("import sys, time; from huggingface_hub import snapshot_download\n"
            "t=time.time()\n"
            "for i in range(6):\n"
            "    try:\n"
            "        p=snapshot_download(sys.argv[1], ignore_patterns=['assets/*','*.png','*.jpg'], token=False,"
            " max_workers=8); break\n"
            "    except Exception as e:\n"
            "        print('retry', i, repr(e)[:300], flush=True); time.sleep(20)\n"
            "else:\n"
            "    raise SystemExit(3)\n"
            "print('FETCHED', p, round(time.time()-t,1), flush=True)\n")
    rc, s = run_child([sys.executable, "-c", code, REPO], log, child_env(hf_home = hf_home), 5400)
    return {"rc": rc, "seconds": s}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--res", default = "1024,1536,2048")
    ap.add_argument("--arms", default = "B1,H1,H2,B2")
    ap.add_argument("--prompts", type = int, default = 2)
    ap.add_argument("--warmup", type = int, default = 1)
    ap.add_argument("--arm-timeout", type = int, default = 3600)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    obs: dict = {"state": a.state, "platform": sys.platform, "args": vars(a)}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    head = Path(a.checkout).resolve()
    base = head.parent / "base"
    mod = "studio/backend/core/inference/diffusion_qwenimage21_rocm.py"
    obs["has_full_query"] = "INT8_FULL_QUERY_ENV" in (head / mod).read_text(encoding = "utf-8")
    if a.state != "head":
        obs["_skipped"] = ["e2e"]
        obs["skipped"] = "measured at the head state only (base tree = sibling checkout)"
        save()
        return 0
    obs["base_tree"] = str(base)
    obs["base_has_full_query"] = (base / mod).is_file() and "INT8_FULL_QUERY_ENV" in (base / mod).read_text(
        encoding = "utf-8")
    work = out.parent / "q21chunkwork"
    work.mkdir(parents = True, exist_ok = True)
    log = out.parent / "q21chunk_children.log"
    root = Path(os.environ.get("AMD_CI_WORK") or work)
    hf_home = root / "hf_q21chunk"
    obs["fetch"] = fetch(hf_home, log)
    save()
    arms_dir = work / "arms"
    arms_dir.mkdir(exist_ok = True)
    obs["arms"], obs["scores"] = {}, {}
    for res in [int(x) for x in a.res.split(",") if x]:
        fam = f"r{res}"
        for tag in [x for x in a.arms.split(",") if x]:
            tree = base if tag.startswith("B") else head
            backend = tree / "studio" / "backend"
            cmd = [sys.executable, "-u", str(K / "arm.py"), "--root", str(backend), "--kind", "image", "--model",
                   REPO, "--tag", f"{fam}_{tag}", "--out", str(arms_dir),
                   "--load", json.dumps({"model_kind": "pipeline", "speed_mode": "eager"}),
                   "--gen", json.dumps({"width": res, "height": res}),
                   "--prompts", str(a.prompts), "--warmup", str(a.warmup), "--tf", "none", "--prof-step", "-1"]
            alog = arms_dir / f"{fam}_{tag}.log"
            rc, s = run_child(cmd, alog, child_env(hf_home = hf_home), a.arm_timeout, cwd = str(backend))
            try:
                rec = json.loads((arms_dir / f"{fam}_{tag}" / "record.json").read_text(encoding = "utf-8"))
            except Exception as exc:  # noqa: BLE001
                rec = {"verdict": "error", "error": f"no record: {exc}"[:300]}
            for k in KEEP:
                rec.pop(k, None)
            text = alog.read_text(encoding = "utf-8", errors = "replace") if alog.is_file() else ""
            rec["lines"] = [x[:600] for x in text.splitlines()
                            if any(t in x for t in ("int8_attention", "qwenimage21", "OutOfMemory", "out of memory",
                                                    "Traceback", "Error"))][:80]
            rec["log_tail"] = text[-2500:]
            rec.update({"rc": rc, "arm_seconds": s, "tree": tag[0], "res": res})
            obs["arms"][f"{fam}_{tag}"] = rec
            save()
        sc_log = work / "score.log"
        if not obs.get("lpips_installed"):
            for inst in ([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "lpips"],
                         ["uv", "pip", "install", "-q", "--python", sys.executable, "--no-deps", "lpips"]):
                try:
                    if subprocess.run(inst, capture_output = True, timeout = 600).returncode == 0:
                        obs["lpips_installed"] = True
                        break
                except Exception:  # noqa: BLE001
                    continue
        rc, _ = run_child([sys.executable, "-u", str(K / "score.py"), "--out", str(arms_dir), "--family", fam,
                           "--ref", "B1", "--pairs", "H2:H1,B2:H1,H2:B2", "--kind", "image"], sc_log,
                          child_env(hf_home = hf_home), 1800)
        try:
            obs["scores"][fam] = json.loads((arms_dir / f"scores_{fam}.json").read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            obs["scores"][fam] = {"error": repr(exc)[:300], "rc": rc,
                                  "tail": sc_log.read_text(encoding = "utf-8", errors = "replace")[-1500:]
                                  if sc_log.is_file() else ""}
        save()
    shutil.rmtree(hf_home, ignore_errors = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
