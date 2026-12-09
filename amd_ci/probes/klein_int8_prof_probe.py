#!/usr/bin/env python3
"""Probe: where FLUX.3 klein (distilled) int8 W8A8 spends its step time vs bf16 on gfx1151 (observes only; judged by
criteria/klein_int8_prof.py). Base tree only (origin/main); the head state is skipped.

Per arm (bf16 = transformer_quant none, int8 = transformer_quant int8; text encoder bf16 on both), a fresh process:
  load through DiffusionBackend.begin_load (the route's path), generation 1 (warm: compile, tile race), generation 2
  with the torch profiler (CPU + ROCm kernels) around denoiser call 5 (step 5), CUDA events on every denoiser call of
  both generations, then generation 3 unprofiled (steady s/step). TORCH_LOGS=graph_breaks,recompiles goes to the
  arm's stderr log; dynamo counters are saved.

  python klein_int8_prof_probe.py --state base --checkout states/base --out obs_base.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import statistics as st
import subprocess
import sys
import time
import traceback
from pathlib import Path

MODEL = "unsloth/flux-3-image-klein"
PROMPT = "a red fox sitting in a snowy pine forest at dawn, detailed fur, soft light"
STEPS = 16
PROF_STEP = 5
# bf16 runs the deferred speed profile: generations 1-2 eager, compiled + TunableOp from generation 3
PROF_GEN = 4
ARM_ENV = {
    "int8r128": {"UNSLOTH_NATIVE_INT8_RDNA_TILES": '{"rotq": [128, 32, 8, 1]}'},
    "int8r128k64": {"UNSLOTH_NATIVE_INT8_RDNA_TILES": '{"rotq": [128, 64, 8, 1]}'},
}


def _kernel_table(trace: dict, t0: float, t1: float) -> dict:
    """Aggregate device kernels / memcpy / memset in [t0, t1] (trace us): per-name count + total us, busy union."""
    agg: dict = {}
    iv = []
    for e in trace.get("traceEvents", []):
        if e.get("ph") != "X":
            continue
        cat = str(e.get("cat", "")).lower()
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        ts, dur = float(e.get("ts", 0)), float(e.get("dur", 0))
        if ts < t0 or ts > t1:
            continue
        name = (cat + ":" if cat != "kernel" else "") + str(e.get("name"))
        a = agg.setdefault(name, [0, 0.0])
        a[0] += 1
        a[1] += dur
        iv.append((ts, ts + dur))
    iv.sort()
    busy, cur_s, cur_e = 0.0, None, None
    first = iv[0][0] if iv else None
    last = max((b for _, b in iv), default = None)
    for s, e in iv:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        busy += cur_e - cur_s
    rows = sorted(([k, v[0], round(v[1], 1)] for k, v in agg.items()), key = lambda r: -r[2])
    return {"kernels": rows, "n_launch": len(iv), "kernel_sum_us": round(sum(r[2] for r in rows), 1),
            "busy_union_us": round(busy, 1),
            "first_to_last_us": round(last - first, 1) if iv else None}


def run_arm(arm: str, checkout: str, out: Path) -> int:
    obs: dict = {"arm": arm}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        backend = Path(checkout).resolve() / "studio" / "backend"
        sys.path.insert(0, str(backend))
        import torch
        from torch.profiler import ProfilerActivity, profile

        from core.inference.diffusion import DiffusionBackend

        obs.update({"torch": torch.__version__, "hip": torch.version.hip,
                    "device": torch.cuda.get_device_name(0), "module": sys.modules["core.inference.diffusion"].__file__})
        eng = DiffusionBackend()
        t = time.time()
        eng.begin_load(MODEL, local_files_only = False, transformer_quant = ("int8" if arm.startswith("int8") else "none"),
                       text_encoder_quant = "none")
        while True:
            p = eng.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error":
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.time() - t > 2400:
                raise TimeoutError(f"load not ready: {p}")
            time.sleep(0.5)
        obs["load_s"] = round(time.time() - t, 1)
        stt = eng.status() or {}
        obs["status"] = {k: stt.get(k) for k in ("transformer_quant", "quant", "speed_optims", "attention", "compile",
                                                   "precision", "offload_policy", "memory_mode", "speed_mode",
                                                   "int8_kernel", "w8a8") if k in stt}
        obs["status_keys"] = sorted(stt.keys())
        obs["status_full"] = json.loads(json.dumps(stt, default = str))
        pipe = eng._state.pipe
        tr = pipe.transformer
        obs["transformer_type"] = type(tr).__name__
        state = {"gen": 0, "i": 0, "events": {}, "prof": None}

        def pre(mod, args, kwargs = None):
            g = state["gen"]
            ev = torch.cuda.Event(enable_timing = True)
            ev.record()
            state["events"].setdefault(g, []).append(ev)
            if g == PROF_GEN and state["i"] == PROF_STEP and state["prof"] is not None:
                torch.cuda.synchronize()
                state["prof"].start()
                state["prof_t"] = time.perf_counter()
            state["i"] += 1

        def post(mod, args, output, kwargs = None):
            g = state["gen"]
            if g == PROF_GEN and state["i"] == PROF_STEP + 1 and state["prof"] is not None and "prof_t" in state:
                torch.cuda.synchronize()
                obs["prof_step_wall_ms"] = round((time.perf_counter() - state["prof_t"]) * 1000, 2)
                state["prof"].stop()
                state["prof_done"] = True
            return None

        h1 = tr.register_forward_pre_hook(pre)
        h2 = tr.register_forward_hook(post)
        gens = []
        for g in (1, 2, 3, 4):
            state["gen"], state["i"] = g, 0
            if g == PROF_GEN:
                state["prof"] = profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA],
                                        record_shapes = False, with_stack = False)
            whole = False
            if whole:  # hooks never saw step 5: profile all of generation 3 instead
                state["prof"] = profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA])
                state["prof"].start()
                obs["prof_whole_gen3"] = True
            t = time.time()
            res = eng.generate(prompt = PROMPT, width = 1024, height = 1024, steps = STEPS, guidance = 1.0, seed = g)
            torch.cuda.synchronize()
            wall = time.time() - t
            if whole:
                state["prof"].stop()
                state["prof_done"] = True
            evs = state["events"].get(g, [])
            dts = [round(evs[i].elapsed_time(evs[i + 1]), 2) for i in range(len(evs) - 1)]
            gens.append({"gen": g, "s_per_image": round(wall, 3), "calls": len(evs), "step_ms": dts,
                         "steady_ms_from2": round(st.median(dts[2:]), 2) if len(dts) > 3 else None,
                         "mean_ms_from2": round(sum(dts[2:]) / len(dts[2:]), 2) if len(dts) > 3 else None})
            if g in (1, 4):
                try:
                    res["images"][0].save(out.with_name(f"img_{arm}_g{g}.png"))
                except Exception as e:  # noqa: BLE001
                    obs["img_err"] = repr(e)
            obs["gens"] = gens
            save()
        h1.remove()
        h2.remove()
        if state.get("prof_done"):
            tp = out.with_name(f"trace_{arm}.json")
            state["prof"].export_chrome_trace(str(tp))
            trace = json.loads(tp.read_text(encoding = "utf-8"))
            with gzip.open(str(tp) + ".gz", "wt", encoding = "utf-8") as f:
                json.dump(trace, f)
            tp.unlink()
            obs["prof"] = _kernel_table(trace, float("-inf"), float("inf"))
            # CPU ops: top host-side ops by self CPU time
            ka = state["prof"].key_averages()
            obs["cpu_top"] = [[e.key, e.count, round(e.self_cpu_time_total / 1000, 2)]
                              for e in sorted(ka, key = lambda e: -e.self_cpu_time_total)[:60]]
        else:
            obs["prof_error"] = f"profiler window not reached (calls = {len(state['events'].get(PROF_GEN, []))})"
        try:
            from torch._dynamo.utils import counters

            obs["dynamo_counters"] = {k: dict(v) for k, v in counters.items()
                                      if k in ("graph_break", "stats", "recompiles", "unimplemented", "frames")}
        except Exception as e:  # noqa: BLE001
            obs["dynamo_err"] = repr(e)
        obs["verdict"] = "ok"
    except BaseException as e:  # noqa: BLE001
        obs["verdict"] = "error"
        obs["error"] = repr(e)
        obs["traceback"] = traceback.format_exc()[-6000:]
    save()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--arm", default = None)
    ap.add_argument("--arms", default = "bf16,int8,int8r128,int8r128k64")
    a = ap.parse_args()
    out = Path(a.out)
    if a.arm:
        return run_arm(a.arm, a.checkout, out)
    obs: dict = {"state": a.state, "arms": [], "errors": []}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    if a.state != "base":
        obs.update({"skipped": "measured on the base tree (origin/main) only", "verdict": "skipped"})
        save()
        return 0
    work = out.parent / "klein_prof"
    work.mkdir(parents = True, exist_ok = True)
    if os.environ.get("RUNNER_TEMP"):
        os.environ["HF_HOME"] = os.path.join(os.environ["RUNNER_TEMP"], "ki8_hf_home")
    # the C4 bench harness invariants: AOTriton opt-in on, CI unset
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    os.environ.pop("CI", None)
    obs["env"] = {k: os.environ.get(k) for k in ("HF_HOME", "UNSLOTH_STUDIO_HOME", "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL")}
    try:
        from huggingface_hub import snapshot_download

        t = time.time()
        snapshot_download(MODEL, allow_patterns = ["*.json", "transformer/*", "text_encoder/*", "vae/*"])
        obs["download_s"] = round(time.time() - t, 1)
    except Exception as e:  # noqa: BLE001
        obs["errors"].append(f"download: {e!r}")
    save()
    for i, arm in enumerate(a.arms.split(",")):
        ao = work / f"arm{i}_{arm}.json"
        log = work / f"arm{i}_{arm}.log"
        env = dict(os.environ)
        env["TORCH_LOGS"] = "graph_breaks,recompiles"
        env["PYTHONUNBUFFERED"] = "1"
        env.update(ARM_ENV.get(arm, {}))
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
            txt = log.read_text(encoding = "utf-8", errors = "replace").splitlines()
            rec["graph_break_lines"] = [ln[:400] for ln in txt if "Graph break" in ln or "graph_break" in ln][:80]
            rec["recompile_lines"] = [ln[:400] for ln in txt if "ecompil" in ln][:80]
            rec["log_tail"] = txt[-60:]
        except Exception:  # noqa: BLE001
            pass
        obs["arms"].append(rec)
        save()
    ok = [r for r in obs["arms"] if r.get("verdict") == "ok" and r.get("prof")]
    obs["verdict"] = "ok" if {r["arm"] for r in ok} >= {"bf16", "int8"} else "incomplete"
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
