#!/usr/bin/env python3
"""Probe (H3 row-mod ROCm port, base vs head): MiniMax-H3-Image Auto 2048^2 x 6 steps, two fresh processes per state
(A/A), per-phase split, one profiled steady denoise step, the per-row AdaLN kernel engagement counters, and on every
state a kernel-vs-eager check over the real H3 shapes. Observes only; judged by criteria/h3rm.py.
Derived from the g151l profile probe.

Arms (a fresh process each, --arms picks them):
  kedit_bf16 / kedit_int8: FLUX.3 klein distilled EDIT, 1024^2, 16 steps, one 1024^2 reference image, transformer
    "none" (what Auto resolves) / "int8" (the pinned arm), text encoder int8 on both (as the bench arms).
  kt2i_bf16 / kt2i_int8: the same model as text-to-image (no reference), for the edit-vs-t2i step contrast.
  h3_int8 / h3_int8_compile: MiniMax-H3-Image 2048^2, 6 steps, int8 DiT + int8 TE (the pinned arm, and what Auto
    resolves after #22348); _compile adds UNSLOTH_H3_IMAGE_COMPILE=1.
Per generation (new prompt + new reference each, so no prompt / reference cache hit): wall, CUDA events on every
denoiser call, synced wall marks for: start -> first denoiser call (text encode + reference encode + prep), the VAE
encode / decode calls, the text encoder calls, last denoiser call -> end. The torch profiler (CPU + ROCm kernels)
wraps one steady denoiser call of PROF_GEN.

  python g151l_prof_probe.py --state base --checkout states/base --out obs_base.json --arms kedit_bf16,kedit_int8
"""
from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
import os
import statistics as st
import subprocess
import sys
import time
import traceback
from pathlib import Path

KLEIN = "unsloth/flux-3-image-klein"
H3 = "MiniMaxAI/MiniMax-H3-Image"
PROMPTS = [
    "a red fox sitting in a snowy pine forest at dawn, detailed fur, soft light",
    "an old lighthouse on a rocky coast during a storm, dramatic waves, overcast sky",
    "a bowl of ramen on a wooden table, steam rising, shallow depth of field",
    "a vintage bicycle leaning against a yellow wall in a narrow street, afternoon sun",
    "a hot air balloon over green hills at sunrise, wide angle, mist in the valleys",
]
EDITS = [
    "make it a rainy night with neon reflections",
    "turn the scene into a watercolor painting",
    "add a small orange cat in the foreground",
    "change the season to autumn with red leaves",
    "make it look like a pencil sketch",
]
ARMS = {
    "kedit_bf16": dict(model = KLEIN, tq = "none", te = "int8", edit = True, steps = 16, size = 1024, prof_gen = 4, prof_step = 5),
    "kedit_int8": dict(model = KLEIN, tq = "int8", te = "int8", edit = True, steps = 16, size = 1024, prof_gen = 4, prof_step = 5),
    # the same int8 arm again, after a bf16 arm wrote the persisted probe / compile caches (order check)
    "kedit_int8b": dict(model = KLEIN, tq = "int8", te = "int8", edit = True, steps = 16, size = 1024, prof_gen = 4, prof_step = 5),
    "kt2i_bf16": dict(model = KLEIN, tq = "none", te = "int8", edit = False, steps = 16, size = 1024, prof_gen = 4, prof_step = 5),
    "kt2i_int8": dict(model = KLEIN, tq = "int8", te = "int8", edit = False, steps = 16, size = 1024, prof_gen = 4, prof_step = 5),
    "h3_auto": dict(model = H3, tq = None, te = None, edit = False, steps = 6, size = 2048, prof_gen = 3, prof_step = 3),
    "h3_int8": dict(model = H3, tq = "int8", te = "int8", edit = False, steps = 6, size = 2048, prof_gen = 3, prof_step = 3),
    "h3_int8_compile": dict(model = H3, tq = "int8", te = "int8", edit = False, steps = 6, size = 2048, prof_gen = 3,
                            prof_step = 3, env = {"UNSLOTH_H3_IMAGE_COMPILE": "1"}),
}
NGEN = int(os.environ.get("H3RM_NGEN") or 4)


def _ref_png_b64(i: int, size: int) -> str:
    """A deterministic 'scene' (sky gradient, ground, a few shapes), distinct per generation."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (size, size))
    d = ImageDraw.Draw(im)
    for y in range(size):
        t = y / size
        d.line([(0, y), (size, y)], fill = (int(80 + 120 * t), int(140 + 60 * t), int(230 - 100 * t)))
    d.rectangle([0, int(size * 0.62), size, size], fill = (60 + 20 * i, 120, 50))
    d.ellipse([int(size * 0.65), int(size * 0.1), int(size * 0.85), int(size * 0.3)], fill = (250, 220, 90))
    d.rectangle([int(size * (0.15 + 0.05 * i)), int(size * 0.4), int(size * (0.4 + 0.05 * i)), int(size * 0.7)],
                fill = (170, 60 + 30 * i, 50))
    d.polygon([(int(size * (0.12 + 0.05 * i)), int(size * 0.4)), (int(size * (0.275 + 0.05 * i)), int(size * 0.25)),
               (int(size * (0.43 + 0.05 * i)), int(size * 0.4))], fill = (90, 40, 30))
    b = io.BytesIO()
    im.save(b, format = "PNG", compress_level = 1)
    return base64.b64encode(b.getvalue()).decode("ascii")


def _kernel_table(trace: dict) -> dict:
    agg: dict = {}
    iv = []
    for e in (trace.get("traceEvents", []) if isinstance(trace, dict) else trace):
        if e.get("ph") != "X":
            continue
        cat = str(e.get("cat", "")).lower()
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        ts, dur = float(e.get("ts", 0)), float(e.get("dur", 0))
        name = (cat + ":" if cat != "kernel" else "") + str(e.get("name"))
        a = agg.setdefault(name, [0, 0.0])
        a[0] += 1
        a[1] += dur
        iv.append((ts, ts + dur))
    iv.sort()
    busy, cur_s, cur_e = 0.0, None, None
    for s, e in iv:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        busy += cur_e - cur_s
    rows = sorted(([k[:300], v[0], round(v[1], 1)] for k, v in agg.items()), key = lambda r: -r[2])
    return {"kernels": rows[:400], "n_launch": len(iv), "kernel_sum_us": round(sum(r[2] for r in rows), 1),
            "busy_union_us": round(busy, 1),
            "first_to_last_us": round(iv[-1][1] - iv[0][0], 1) if iv else None}


def run_arm(arm: str, checkout: str, out: Path) -> int:
    cfg = ARMS[arm]
    obs: dict = {"arm": arm, "cfg": {k: v for k, v in cfg.items()}}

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
        eng.begin_load(cfg["model"], local_files_only = False, transformer_quant = cfg["tq"],
                       text_encoder_quant = cfg["te"])
        while True:
            p = eng.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error":
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.time() - t > 3000:
                raise TimeoutError(f"load not ready: {p}")
            time.sleep(0.5)
        obs["load_s"] = round(time.time() - t, 1)
        stt = eng.status() or {}
        obs["status_full"] = json.loads(json.dumps(stt, default = str))
        pipe = eng._state.pipe
        tr = pipe.transformer
        obs["transformer_type"] = type(tr).__name__
        obs["pipe_type"] = type(pipe).__name__
        sync = torch.cuda.synchronize
        state = {"gen": 0, "i": 0, "events": {}, "prof": None, "marks": {}}

        def mark(name):
            # a CUDA event, not a host sync: eager routes stay launch-ahead (times = device timeline)
            ev = torch.cuda.Event(enable_timing = True)
            ev.record()
            state["marks"].setdefault(state["gen"], []).append((name, ev))

        def pre(mod, args, kwargs = None):
            g = state["gen"]
            if state["i"] == 0:
                mark("dit_first")
            ev = torch.cuda.Event(enable_timing = True)
            ev.record()
            state["events"].setdefault(g, []).append(ev)
            if g == cfg["prof_gen"] and state["i"] == cfg["prof_step"] and state["prof"] is not None:
                sync()
                state["prof"].start()
                state["prof_t"] = time.perf_counter()
            state["i"] += 1

        def post(mod, args, output, kwargs = None):
            g = state["gen"]
            if g == cfg["prof_gen"] and state["i"] == cfg["prof_step"] + 1 and state["prof"] is not None \
                    and "prof_t" in state and not state.get("prof_done"):
                sync()
                obs["prof_step_wall_ms"] = round((time.perf_counter() - state["prof_t"]) * 1000, 2)
                state["prof"].stop()
                state["prof_done"] = True
            return None

        hooks = [tr.register_forward_pre_hook(pre), tr.register_forward_hook(post)]

        def wrap(obj, attr, label):
            fn = getattr(obj, attr, None)
            if fn is None or getattr(fn, "_g151l", False):
                return False

            def w(*a, **k):
                mark(label + "_start")
                r = fn(*a, **k)
                mark(label + "_end")
                return r
            w._g151l = True
            try:
                setattr(obj, attr, w)
                return True
            except Exception:  # noqa: BLE001
                return False

        wrapped = []
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            for a in ("encode", "decode", "_decode", "tiled_decode"):
                if wrap(vae, a, "vae_" + a):
                    wrapped.append("vae." + a)
        te = getattr(pipe, "text_encoder", None)
        if te is not None and hasattr(te, "register_forward_pre_hook"):
            hooks.append(te.register_forward_pre_hook(lambda m, a, k = None: mark("te_start")))
            hooks.append(te.register_forward_hook(lambda m, a, o, k = None: mark("te_end")))
            wrapped.append("text_encoder.forward")
        for a in ("encode_prompt",):
            if wrap(pipe, a, "encode_prompt"):
                wrapped.append("pipe." + a)
        obs["wrapped"] = wrapped

        def post_last(mod, args, output, kwargs = None):
            mark("dit_end")
            return None
        hooks.append(tr.register_forward_hook(post_last))

        gens = []
        for g in range(1, NGEN + 1):
            state["gen"], state["i"] = g, 0
            if g == cfg["prof_gen"]:
                state["prof"] = profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA],
                                        record_shapes = True, with_stack = False)
            kw = dict(prompt = (EDITS if cfg["edit"] else PROMPTS)[(g - 1) % 5], width = cfg["size"],
                      height = cfg["size"], steps = cfg["steps"], guidance = 1.0, seed = 1000 + g)
            if cfg["edit"]:
                kw["init_image"] = _ref_png_b64(g, 1024)
                kw["workflow"] = "edit"
            sync()
            t0 = time.perf_counter()
            ev0 = torch.cuda.Event(enable_timing = True)
            ev0.record()
            state["marks"][g] = [("start", ev0)]
            res = eng.generate(**kw)
            sync()
            t1 = time.perf_counter()
            ev1 = torch.cuda.Event(enable_timing = True)
            ev1.record()
            sync()
            dev_total = ev0.elapsed_time(ev1) / 1000
            mk = [(n, ev0.elapsed_time(e) / 1000) for n, e in state["marks"].get(g, [])]
            evs = state["events"].get(g, [])
            dts = [round(evs[i].elapsed_time(evs[i + 1]), 2) for i in range(len(evs) - 1)]
            first = next((ts for n, ts in mk if n == "dit_first"), None)
            ends = [ts for n, ts in mk if n == "dit_end"]
            phases = {"device_total_s": round(dev_total, 3),
                      "pre_denoise_s": round(first, 3) if first is not None else None,
                      "denoise_s": round(ends[-1] - first, 3) if first is not None and ends else None,
                      "post_denoise_s": round(dev_total - ends[-1], 3) if ends else None}
            for lab in ("te", "vae_encode", "vae_decode", "vae__decode", "vae_tiled_decode", "encode_prompt"):
                ss = [ts for n, ts in mk if n == lab + "_start"]
                ee = [ts for n, ts in mk if n == lab + "_end"]
                if ss and ee:
                    phases[lab + "_s"] = round(sum(e - s for s, e in zip(ss, ee)), 3)
                    phases[lab + "_n"] = len(ss)
            gens.append({"gen": g, "s_per_image": round(t1 - t0, 3), "calls": len(evs), "step_ms": dts,
                         "steady_ms_from2": round(st.median(dts[2:]), 2) if len(dts) > 3 else None,
                         "phases": phases,
                         "marks": [(n, round(ts, 3)) for n, ts in mk if n != "dit_end"][:80]})
            try:
                if True:
                    res["images"][0].save(out.with_name(f"img_{out.stem}_g{g}.png"))
            except Exception as e:  # noqa: BLE001
                obs["img_err"] = repr(e)
            obs["gens"] = gens
            save()
        for h in hooks:
            h.remove()
        if state.get("prof_done"):
            tp = out.with_name(f"trace_{out.stem}.json")
            state["prof"].export_chrome_trace(str(tp))
            trace = json.loads(tp.read_text(encoding = "utf-8"))
            with gzip.open(str(tp) + ".gz", "wt", encoding = "utf-8") as f:
                json.dump(trace, f)
            tp.unlink()
            obs["prof"] = _kernel_table(trace)
            ka = state["prof"].key_averages(group_by_input_shape = True)
            obs["dev_top_shapes"] = [[e.key, str(e.input_shapes)[:200], e.count,
                                      round(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) / 1000, 2)]
                                     for e in sorted(ka, key = lambda e: -getattr(e, "self_device_time_total",
                                                                                  getattr(e, "self_cuda_time_total", 0)))[:80]]
        else:
            obs["prof_error"] = f"profiler window not reached (calls = {len(state['events'].get(cfg['prof_gen'], []))})"
        try:
            rm = sys.modules.get("core.inference.video_minimax_h3_rowmod")
            if rm is None:
                import core.inference.video_minimax_h3_rowmod as rm
            try:
                import core.inference.diffusion_attention as _A
                obs["heads_major_failed"] = getattr(_A, "_HM_FAILED", None)
            except Exception:  # noqa: BLE001
                pass
            obs["rowmod"] = {"file": rm.__file__, "stats": dict(rm.STATS),
                             "verdicts": {str(k): v for k, v in rm._VERDICTS.items()},
                             "installed_blocks": sum(1 for b in getattr(tr, "transformer_blocks", ())
                                                     if b.__dict__.get(rm._FORWARD_MARK))}
        except Exception as e:  # noqa: BLE001
            obs["rowmod_err"] = repr(e)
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


def kcheck(checkout: str, out: Path) -> int:
    """Kernels vs the eager chain on the real H3-Image shapes (hidden 5376; 2048^2 = 16384 image rows + text rows),
    bf16 and fp16, several seeds. On base the ROCm gate refuses (recorded, nothing to compare)."""
    obs: dict = {"arm": "kcheck"}
    try:
        backend = Path(checkout).resolve() / "studio" / "backend"
        sys.path.insert(0, str(backend))
        import torch
        import core.inference.video_minimax_h3_rowmod as R

        obs.update({"file": R.__file__, "torch": torch.__version__, "device": torch.cuda.get_device_name(0)})
        x0 = torch.zeros(1, 8, 5376, device = "cuda", dtype = torch.bfloat16)
        i0 = torch.zeros(8, dtype = torch.long, device = "cuda")
        obs["eligible_bf16"] = bool(R._eligible(x0, i0, x0[0]))
        obs["launch_opts"] = R._launch_opts() if hasattr(R, "_launch_opts") else None
        rows = []
        if obs["eligible_bf16"]:
            for dtype in (torch.bfloat16, torch.float16):
                obs[f"check_{dtype}"] = R._check(torch.device("cuda"), dtype, 5376)
                for seed, n in ((1, 16384 + 512), (2, 16384 + 77), (3, 4096), (4, 1031)):
                    x, (s0, s1, s2, *_r), idx, o = R._probe("cuda", dtype, 5376, seed, rows = n)
                    a, b = R._launch_modulate(x, s1, s0, idx), R.reference_modulate(x, s1, s0, idx)
                    c, d = R._launch_gated(x, s2, o, idx), R.reference_gated_residual(x, s2, o, idx)
                    diff = lambda u, v: float((u.float() - v.float()).abs().max())
                    rows.append({"dtype": str(dtype), "rows": n, "seed": seed,
                                 "mod_equal": bool(torch.equal(a, b)), "mod_maxabs": diff(a, b),
                                 "gated_equal": bool(torch.equal(c, d)), "gated_maxabs": diff(c, d)})
        obs["rows"] = rows
        obs["all_equal"] = bool(rows) and all(r["mod_equal"] and r["gated_equal"] for r in rows)
        try:
            import core.inference.diffusion_attention as A

            hm = {"has_fast": hasattr(A, "_fast_heads_major")}
            if hm["has_fast"]:
                full = torch.randn(1, 4113, 7168, device = "cuda", dtype = torch.bfloat16)
                t = full.unflatten(-1, (56, 128))
                fast = A._fast_heads_major(t)
                ref = t.permute(0, 2, 1, 3).contiguous()
                hm["engaged"] = fast is not None
                hm["equal"] = bool(fast is not None and torch.equal(fast, ref))
                if fast is not None:
                    def _ms(fn):
                        for _ in range(3):
                            fn()
                        ts = []
                        for _ in range(9):
                            a0, b0 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                            a0.record(); fn(); b0.record(); b0.synchronize(); ts.append(a0.elapsed_time(b0))
                        return sorted(ts)[4]
                    hm["stock_ms"] = _ms(lambda: t.permute(0, 2, 1, 3).contiguous())
                    hm["fast_ms"] = _ms(lambda: A._fast_heads_major(t))
            obs["heads_major"] = hm
        except Exception as e:  # noqa: BLE001
            obs["heads_major"] = {"error": repr(e)}
        obs["verdict"] = "ok"
    except BaseException as e:  # noqa: BLE001
        obs["verdict"] = "error"
        obs["error"] = repr(e)
        obs["traceback"] = traceback.format_exc()[-6000:]
    out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--arm", default = None)
    ap.add_argument("--arms", default = "kedit_bf16,kedit_int8")
    ap.add_argument("--abba", default = "", help = "head state only: e.g. W,A,B,B,A,A,B (W = untimed base warm-up)")
    a = ap.parse_args()
    out = Path(a.out)
    if a.arm == "kcheck":
        return kcheck(a.checkout, out)
    if a.arm:
        return run_arm(a.arm, a.checkout, out)
    obs: dict = {"state": a.state, "arms": [], "errors": [], "requested_arms": a.arms}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    work = out.parent / f"h3rm_{a.state}"
    work.mkdir(parents = True, exist_ok = True)
    if os.environ.get("RUNNER_TEMP"):
        os.environ["HF_HOME"] = os.path.join(os.environ["RUNNER_TEMP"], "h3rm_hf_home")
    # the C4 bench harness invariants: AOTriton opt-in on, CI unset
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    os.environ.pop("CI", None)
    obs["env"] = {k: os.environ.get(k) for k in ("HF_HOME", "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL")}
    plan = [("kcheck", "kcheck", a.checkout)]
    base_co = str(Path(a.checkout).resolve().parent / "base")
    if a.abba and a.state == "head":
        # one job, one process order: W (untimed warm-up: cold download + one render) then base (A) and head (B)
        # fresh processes in the given order; base processes import the base checkout (checked per arm)
        arm = [x for x in a.arms.split(",") if x][0]
        for tok in a.abba.split(","):
            plan.append((arm, {"W": "warm", "A": "base", "B": "head"}[tok], a.checkout if tok == "B" else base_co))
    elif not a.abba:
        plan += [(x, a.state, a.checkout) for x in a.arms.split(",") if x]
    obs["plan"] = [(x, s) for x, s, _ in plan]
    for i, (arm, side, co) in enumerate(plan):
        ao = work / f"arm{i}_{side}_{arm}.json"
        log = work / f"arm{i}_{side}_{arm}.log"
        env = dict(os.environ)
        if co != a.checkout:
            # the other tree: its checkout on PYTHONPATH instead of this state's, and no import audit for it
            parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
            parts = [co if os.path.normcase(os.path.abspath(p)) == os.path.normcase(os.path.abspath(a.checkout))
                     else p for p in parts if p != env.get("AMD_CI_AUDIT_SITE")]
            env["PYTHONPATH"] = os.pathsep.join(parts)
            env["AMD_CI_CHECKOUT"] = co
            for k in ("AMD_CI_AUDIT_DIR", "AMD_CI_AUDIT_SITE", "AMD_CI_AUDIT_PACKAGES"):
                env.pop(k, None)
        if side == "warm":
            env["H3RM_NGEN"] = "1"
        env["TORCH_LOGS"] = "graph_breaks,recompiles"
        env["PYTHONUNBUFFERED"] = "1"
        env.update(ARMS.get(arm, {}).get("env", {}))
        t = time.time()
        with open(log, "w", encoding = "utf-8") as lf:
            try:
                rc = subprocess.run([sys.executable, os.path.abspath(__file__), "--state", a.state, "--checkout",
                                     co, "--out", str(ao), "--arm", arm], env = env, stdout = lf,
                                    stderr = subprocess.STDOUT, timeout = 3600).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        rec = {"i": i, "arm": arm, "side": side, "checkout": co, "rc": rc, "wall_s": round(time.time() - t, 1), "log": str(log)}
        try:
            rec.update(json.loads(ao.read_text(encoding = "utf-8")))
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"no arm json: {e!r}"
        try:
            txt = log.read_text(encoding = "utf-8", errors = "replace").splitlines()
            rec["route_lines"] = [ln[:700] for ln in txt if any(s in ln for s in (
                "diffusion.loaded", "native_quant", "minimax_h3_image", "attention:", "flux3", "compile",
                "speed", "cuda_graph", "reference", "edit", "tile race", "h3_rowmod"))][:120]
            rec["graph_break_lines"] = [ln[:400] for ln in txt if "Graph break" in ln or "graph_break" in ln][:60]
            rec["recompile_lines"] = [ln[:400] for ln in txt if "ecompil" in ln][:60]
            rec["log_tail"] = txt[-60:]
        except Exception:  # noqa: BLE001
            pass
        obs["arms"].append(rec)
        save()
    ok = [r for r in obs["arms"] if r.get("verdict") == "ok" and (r.get("prof") or r.get("arm") == "kcheck")]
    obs["verdict"] = "ok" if len(ok) == len(obs["arms"]) and ok else "incomplete"
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
