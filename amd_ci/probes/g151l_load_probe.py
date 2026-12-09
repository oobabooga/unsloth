#!/usr/bin/env python3
"""Probe: where FLUX.3 Klein's int8 Auto load + first image spend time vs the bf16 load on gfx1151 (observes only;
judged by criteria/g151l_load.py). Head tree only (the head carries the int8 Auto row); the base state is skipped.

Arms (a fresh process each; HF files pre-downloaded by a prefetch arm so no arm pays a download):
  bf16_cold  transformer "none" (= what base Auto loads), fresh Studio home + fresh Triton / Inductor caches
  int8_cold  Auto (head: int8 W8A8 read from the hosted ConvRot file), fresh home + caches
  int8_warm  Auto again on int8_cold's home + caches (a returning user)
  bf16_warm  "none" again on bf16_cold's home + caches
Per arm: load wall (begin_load -> ready), first t2i image wall, second image wall; a stack sampler (every 10 ms, all
threads) over the load window and over the first image, aggregated per function (inclusive) so the load thread's
time is attributed; the resolved line and every diffusion.* log line with its offset.

  python g151l_load_probe.py --state head --checkout states/head --out obs_head.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

MODEL = "unsloth/flux-3-image-klein"
PROMPTS = ["a red fox sitting in a snowy pine forest at dawn, detailed fur, soft light",
           "an old lighthouse on a rocky coast during a storm, dramatic waves, overcast sky",
           "a bowl of ramen on a wooden table, steam rising, shallow depth of field"]
ARMS = {"prefetch": None, "bf16_cold": "none", "int8_cold": None, "int8_warm": None, "bf16_warm": "none"}
HOME_OF = {"bf16_cold": "bf16", "bf16_warm": "bf16", "int8_cold": "int8", "int8_warm": "int8", "prefetch": "prefetch"}


class Sampler:
    """Samples every thread's stack; inclusive per-function counts (each function once per sample per thread)."""

    def __init__(self, period = 0.01):
        self.period = period
        self.counts = collections.Counter()
        self.leaf = collections.Counter()
        self.n = 0
        self._stop = threading.Event()
        self._me = None

    def _run(self):
        while not self._stop.is_set():
            for tid, frame in sys._current_frames().items():
                if tid == self._me:
                    continue
                seen = set()
                f = frame
                first = True
                while f is not None:
                    co = f.f_code
                    key = f"{os.path.basename(co.co_filename)}:{co.co_name}"
                    if first:
                        self.leaf[key + f":{f.f_lineno}"] += 1
                        first = False
                    if key not in seen:
                        seen.add(key)
                        self.counts[key] += 1
                    f = f.f_back
            self.n += 1
            time.sleep(self.period)

    def __enter__(self):
        t = threading.Thread(target = self._run, daemon = True)
        t.start()
        self._me = t.ident
        self._t = t
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()

    def top(self, k = 80):
        s = max(self.n, 1)
        return {"samples": self.n, "period_s": self.period,
                "inclusive": [[name, round(c * self.period, 2)] for name, c in self.counts.most_common(k)],
                "leaf": [[name, round(c * self.period, 2)] for name, c in self.leaf.most_common(40)],
                "_norm": s}


def run_arm(arm: str, checkout: str, out: Path) -> int:
    obs: dict = {"arm": arm}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        backend = Path(checkout).resolve() / "studio" / "backend"
        sys.path.insert(0, str(backend))
        import logging

        records = []
        t_import = time.perf_counter()

        class H(logging.Handler):
            def emit(self, rec):
                try:
                    msg = rec.getMessage()
                except Exception:  # noqa: BLE001
                    msg = str(rec.msg)
                if "diffusion" in msg or "video" in msg:
                    records.append([round(time.perf_counter() - t_import, 2), msg[:300]])

        logging.getLogger().addHandler(H())
        import torch

        from core.inference.diffusion import DiffusionBackend

        obs.update({"torch": torch.__version__, "hip": torch.version.hip, "device": torch.cuda.get_device_name(0),
                    "module": sys.modules["core.inference.diffusion"].__file__})
        eng = DiffusionBackend()
        t0 = time.perf_counter()
        obs["t_load_start"] = round(t0 - t_import, 2)
        with Sampler() as s_load:
            eng.begin_load(MODEL, local_files_only = False, transformer_quant = ARMS[arm], speed_mode = "default")
            while True:
                p = eng.load_progress() or {}
                if p.get("phase") == "ready":
                    break
                if p.get("phase") == "error":
                    raise RuntimeError(f"load failed: {p.get('error')}")
                if time.perf_counter() - t0 > 2400:
                    raise TimeoutError(f"load not ready: {p}")
                time.sleep(0.05)
        obs["load_s"] = round(time.perf_counter() - t0, 2)
        obs["load_profile"] = s_load.top()
        stt = eng.status() or {}
        obs["status"] = json.loads(json.dumps({k: stt.get(k) for k in ("resolved", "transformer_quant", "quant")},
                                              default = str))
        save()
        if arm == "prefetch":
            obs["verdict"] = "ok"
            obs["log"] = records
            save()
            return 0
        gens = []
        for i, prompt in enumerate(PROMPTS):
            torch.cuda.synchronize()
            t = time.perf_counter()
            if i == 0:
                with Sampler() as s_gen:
                    eng.generate(prompt = prompt, width = 1024, height = 1024, steps = 16, guidance = 1.0,
                                 seed = 1000 + i)
                    torch.cuda.synchronize()
                obs["first_image_profile"] = s_gen.top()
            else:
                eng.generate(prompt = prompt, width = 1024, height = 1024, steps = 16, guidance = 1.0, seed = 1000 + i)
                torch.cuda.synchronize()
            gens.append(round(time.perf_counter() - t, 2))
            obs["gens_s"] = gens
            save()
        obs["log"] = records
        obs["verdict"] = "ok"
    except BaseException as e:  # noqa: BLE001
        obs["verdict"] = "error"
        obs["error"] = repr(e)
        obs["traceback"] = traceback.format_exc()[-5000:]
    save()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--arm", default = None)
    ap.add_argument("--arms", default = "prefetch,bf16_cold,int8_cold,int8_warm,bf16_warm")
    a = ap.parse_args()
    out = Path(a.out)
    if a.arm:
        return run_arm(a.arm, a.checkout, out)
    obs: dict = {"state": a.state, "arms": [], "errors": [], "requested_arms": a.arms}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    if a.state != "head":
        obs.update({"skipped": "measured on the head tree only", "verdict": "skipped"})
        save()
        return 0
    work = out.parent / "g151l_load"
    work.mkdir(parents = True, exist_ok = True)
    root = Path(os.environ.get("RUNNER_TEMP") or work) / "g151l_load_homes"
    if os.environ.get("RUNNER_TEMP"):
        os.environ["HF_HOME"] = os.path.join(os.environ["RUNNER_TEMP"], "g151l_hf_home")
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    os.environ.pop("CI", None)
    for i, arm in enumerate(a.arms.split(",")):
        home = root / HOME_OF[arm]
        if arm.endswith("_cold") or arm == "prefetch":
            shutil.rmtree(home, ignore_errors = True)
        home.mkdir(parents = True, exist_ok = True)
        env = dict(os.environ)
        env.update({"UNSLOTH_STUDIO_HOME": str(home / "studio"), "TRITON_CACHE_DIR": str(home / "triton"),
                    "TORCHINDUCTOR_CACHE_DIR": str(home / "inductor"), "PYTHONUNBUFFERED": "1"})
        ao = work / f"arm{i}_{arm}.json"
        log = work / f"arm{i}_{arm}.log"
        t = time.time()
        with open(log, "w", encoding = "utf-8") as lf:
            try:
                rc = subprocess.run([sys.executable, os.path.abspath(__file__), "--state", a.state, "--checkout",
                                     a.checkout, "--out", str(ao), "--arm", arm], env = env, stdout = lf,
                                    stderr = subprocess.STDOUT, timeout = 3000).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        rec = {"i": i, "arm": arm, "rc": rc, "wall_s": round(time.time() - t, 1), "log": str(log)}
        try:
            rec.update(json.loads(ao.read_text(encoding = "utf-8")))
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"no arm json: {e!r}"
        try:
            rec["log_tail"] = log.read_text(encoding = "utf-8", errors = "replace").splitlines()[-40:]
        except Exception:  # noqa: BLE001
            pass
        obs["arms"].append(rec)
        save()
    ok = [r for r in obs["arms"] if r.get("verdict") == "ok"]
    obs["verdict"] = "ok" if len(ok) == len(obs["arms"]) else "incomplete"
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
