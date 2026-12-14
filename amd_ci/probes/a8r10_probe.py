#!/usr/bin/env python3
"""Probe: a8 round 10 AMD items on gfx1151, one checkout (state). Observes only (criteria/a8r10.py).

Tasks (each sub-measurement in a fresh child process, so a hang or native crash is an observation):
  widehead   10-4: SDPA head dim 256 / 384 / 512 (VAE shape: 1 head, unmasked), bf16 / fp16, L 1024 / 4096:
             default dispatch, forced flash, forced efficient, and Studio's VAE attention mode from this checkout
             (fused_sdpa_available + ChunkedVaeAttentionMode), each vs a float32 math reference; ms per call.
  fp8pitch   10-2: dequant_rows (this checkout) + F.linear at DiT shapes, fp8 e4m3 and int8 codes, M=4096:
             ms per (dequant + GEMM) and GEMM only, weight stride, sha256 of the output.
  hostclock  10-3: the three race timers from this checkout on two arms of known 1 : 1.25 work, repeated races,
             verdict + ratio, plus a long host-clock truth and raw interleaved event vs host durations.
  miopen     10-1: Wan2.2-TI2V-5B VAE (diffusers, bf16) untiled decode of a 1280x704x121 latent in a fresh process:
             wan_first = MIOpen db installed before any conv; conv_first = H3-Image's MIOpen hook, one conv, then
             the Wan load's install_for_pipe, then decode. Decode s + output sha256.
JSON to --out only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve()


def _w(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, indent = 1, default = str), encoding = "utf-8")


def _setup(checkout: Path) -> None:
    be = str(checkout / "studio" / "backend")
    if be not in sys.path:
        sys.path.insert(0, be)


def _sync(torch):
    torch.cuda.current_stream().synchronize()


def _host_ms(torch, fn, iters):
    _sync(torch)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(torch)
    return (time.perf_counter() - t0) * 1000.0 / iters


def _rel(a, b):
    a = a.float()
    b = b.float()
    num = (a - b).norm().item()
    den = b.norm().item() or 1.0
    return num / den


# ---------------------------------------------------------------- widehead (child)
def child_widehead(checkout: Path, dim: int, case: str) -> dict:
    _setup(checkout)
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from core.inference import diffusion_vae_attn_chunked as vac

    rows = []
    for L in (1024, 4096):
        for dt in (torch.bfloat16, torch.float16):
            g = torch.Generator(device = "cpu").manual_seed(1000 + dim + L)
            q, k, v = (torch.randn(1, 1, L, dim, generator = g) for _ in range(3))
            ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double()).float()
            q, k, v = (t.to("cuda", dt) for t in (q, k, v))
            row = {"L": L, "dtype": str(dt).split(".")[-1], "dim": dim, "case": case}
            try:
                if case == "default":
                    fn = lambda: F.scaled_dot_product_attention(q, k, v)
                elif case in ("flash", "efficient"):
                    be = SDPBackend.FLASH_ATTENTION if case == "flash" else SDPBackend.EFFICIENT_ATTENTION

                    def fn(be = be):
                        with sdpa_kernel([be]):
                            return F.scaled_dot_product_attention(q, k, v)
                elif case == "studio":
                    row["fused_sdpa_available"] = bool(vac.fused_sdpa_available(q, k, v))
                    row["has_guard_fn"] = hasattr(vac, "rocm_untrusted_wide_head_host")
                    if row["has_guard_fn"]:
                        row["guard_host"] = bool(vac.rocm_untrusted_wide_head_host(torch, q.device))
                    mode = vac._mode_class()(vac.score_budget_bytes())

                    def fn(mode = mode):
                        with mode:
                            return F.scaled_dot_product_attention(q, k, v)
                else:
                    raise ValueError(case)
                out = fn()
                _sync(torch)
                o = out.float().cpu()
                row["finite"] = bool(torch.isfinite(o).all())
                row["rel_l2"] = _rel(o, ref) if row["finite"] else None
                row["ms"] = _host_ms(torch, fn, 5)
                if case == "studio":
                    row["chunked"] = getattr(mode, "chunked", None)
                    row["half"] = getattr(mode, "half", None)
            except Exception as exc:  # noqa: BLE001
                row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            rows.append(row)
    return {"rows": rows}


# ---------------------------------------------------------------- fp8pitch (child)
FP8_SHAPES = [  # (N, K): FLUX.2 / Qwen-Image 3072-wide, Z-Image 3840-wide blocks
    (3072, 3072), (9216, 3072), (3072, 9216), (12288, 3072), (3072, 12288),
    (3840, 3840), (11520, 3840), (10240, 3840), (3840, 10240),
]


def child_fp8pitch(checkout: Path, fmt: str) -> dict:
    _setup(checkout)
    import torch
    import torch.nn.functional as F

    from core.inference import diffusion_fp8_dequant as fd

    has_pitch = hasattr(fd, "_rocm_out_pitch")
    M = 4096
    rows = []
    for (N, K) in FP8_SHAPES:
        g = torch.Generator(device = "cpu").manual_seed(N * 7 + K)
        if fmt == "fp8":
            w = (torch.randn(N, K, generator = g) * 0.5).to(torch.float8_e4m3fn)
            codes = w.view(torch.uint8).to("cuda")
            widen = lambda c: c.view(torch.float8_e4m3fn).to(torch.float32)
            fmt_name = "float8_e4m3fn"
        else:
            codes = torch.randint(-127, 128, (N, K), generator = g, dtype = torch.int8).to("cuda")
            widen = lambda c: c.to(torch.float32)
            fmt_name = None
        scale = (torch.rand(N, generator = g) * 0.01 + 0.001).to("cuda", torch.float32)
        x = torch.randn(M, K, generator = g).to("cuda", torch.bfloat16)
        row = {"N": N, "K": K, "M": M, "fmt": fmt}
        try:
            wq = fd.dequant_rows(codes, scale, torch.bfloat16, widen, fmt_name)
            row["w_stride0"] = int(wq.stride(0))
            row["pitch"] = int(fd._rocm_out_pitch(codes, torch.bfloat16)) if has_pitch else 0
            y = F.linear(x, wq)
            _sync(torch)
            row["w_sha"] = hashlib.sha256(wq.contiguous().view(torch.uint16).cpu().numpy().tobytes()).hexdigest()[:16]
            row["y_sha"] = hashlib.sha256(y.contiguous().view(torch.uint16).cpu().numpy().tobytes()).hexdigest()[:16]
            full = lambda: F.linear(x, fd.dequant_rows(codes, scale, torch.bfloat16, widen, fmt_name))
            gemm = lambda: F.linear(x, wq)
            for _ in range(3):
                full()
                gemm()
            fulls, gemms = [], []
            for _ in range(7):
                fulls.append(_host_ms(torch, full, 10))
                gemms.append(_host_ms(torch, gemm, 10))
            row["full_ms"] = sorted(fulls)[3]
            row["gemm_ms"] = sorted(gemms)[3]
            row["full_spread"] = (max(fulls) - min(fulls)) / row["full_ms"]
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        rows.append(row)
    return {"rows": rows, "has_pitch": has_pitch}


# ---------------------------------------------------------------- hostclock (child)
def child_hostclock(checkout: Path) -> dict:
    _setup(checkout)
    import torch

    from core.inference import diffusion_int8_attention as ia
    from core.inference import diffusion_rdna_int8_tile_race as tr
    from core.inference import diffusion_vae_fold_race as vf
    from core.inference import rocm_bf16

    res = {"win_rocm_host_clock": bool(getattr(rocm_bf16, "win_rocm_host_clock", lambda t: None)(torch))
           if hasattr(rocm_bf16, "win_rocm_host_clock") else None}
    sizes = {"small": 1024, "large": 2304}  # arms of ~1 : 1.25 work? tuned below by truth
    out = {}
    for tag, n in (("tiny", 256), ("mid", 1536)):
        a = torch.randn(n, n, device = "cuda", dtype = torch.bfloat16)
        b = torch.randn(n, n, device = "cuda", dtype = torch.bfloat16)
        k2 = int(n * 1.25)
        b2 = torch.randn(n, k2, device = "cuda", dtype = torch.bfloat16)
        a2 = torch.randn(k2, n, device = "cuda", dtype = torch.bfloat16)
        reps = 8 if tag == "mid" else 4

        def fa(*_a):
            for _ in range(reps):
                torch.mm(a, b)

        def fb(*_a):
            for _ in range(reps):
                torch.mm(b2, a2)

        # truth: long host-clock loops, interleaved
        for _ in range(3):
            fa(); fb()
        ta, tb = [], []
        for _ in range(5):
            ta.append(_host_ms(torch, fa, 40))
            tb.append(_host_ms(torch, fb, 40))
        truth = {"a": sorted(ta)[2], "b": sorted(tb)[2]}
        races = {"int8_attention._median_ms": [], "tile_race._time_ms": [], "vae_fold_race._time_ms": []}
        for _ in range(12):
            races["int8_attention._median_ms"].append(ia._median_ms({"a": fa, "b": fb}, rounds = 5))
            races["tile_race._time_ms"].append(tr._time_ms(torch, {"a": fa, "b": fb}))
            races["vae_fold_race._time_ms"].append(vf._time_ms(torch, {"a": fa, "b": fb}, None))
        # raw interleaved events vs host on single launches of the two arms
        raw = []
        for i in range(30):
            f = fa if i % 2 == 0 else fb
            e0 = torch.cuda.Event(enable_timing = True)
            e1 = torch.cuda.Event(enable_timing = True)
            _sync(torch)
            t0 = time.perf_counter()
            e0.record()
            f()
            e1.record()
            e1.synchronize()
            host = (time.perf_counter() - t0) * 1000.0
            raw.append({"arm": "a" if i % 2 == 0 else "b", "event": e0.elapsed_time(e1), "host": host})
        summ = {}
        for name, lst in races.items():
            ratios = [r["b"] / r["a"] if r["a"] > 0 else None for r in lst]
            summ[name] = {
                "wrong_winner": sum(1 for r in lst if not (r["a"] < r["b"])),
                "n": len(lst),
                "ratios": [round(x, 4) if x is not None else None for x in ratios],
                "a_ms": [round(r["a"], 4) for r in lst],
                "b_ms": [round(r["b"], 4) for r in lst],
            }
        out[tag] = {"truth": truth, "truth_ratio": truth["b"] / truth["a"], "races": summ, "raw": raw}
    res["sets"] = out
    return res


# ---------------------------------------------------------------- miopen (child)
WAN_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


def child_miopen(checkout: Path, variant: str) -> dict:
    _setup(checkout)
    import logging

    import torch
    import torch.nn.functional as F

    log = logging.getLogger("a8r10")
    from core.inference import diffusion_rocm_miopen_db as md
    from core.inference import diffusion_speed as ds
    from core.inference import diffusion_minimax_h3_image_speed as h3s

    res = {"variant": variant, "has_seed_process": hasattr(md, "seed_process")}
    ok, why = md.eligible()
    res["eligible"] = [ok, why]
    arch = md._arch()
    res["stack"] = md.current_stack(arch) if arch else None
    res["shipped_db"] = str(md.shipped_db(res["stack"])) if res["stack"] else None

    class _Pipe:
        pass

    pipe = _Pipe()
    if variant == "wan_first":
        res["immediate"] = ds._enable_miopen_immediate(None)
        res["install"] = md.install_for_pipe(pipe, None, log)
        res["env_at_first_conv"] = os.environ.get(md.USER_DB_ENV)
    elif variant == "conv_first":
        res["immediate"] = h3s._rocm_miopen_immediate(torch.device("cuda"), log)
        res["env_at_first_conv"] = os.environ.get(md.USER_DB_ENV)
        x = torch.randn(1, 16, 64, 64, device = "cuda", dtype = torch.bfloat16)
        w = torch.randn(32, 16, 3, 3, device = "cuda", dtype = torch.bfloat16)
        F.conv2d(x, w, padding = 1)
        _sync(torch)
        # an earlier pipeline unloading (H3-Image never claimed via install_for_pipe; any other claim released)
        res["install"] = md.install_for_pipe(pipe, None, log)
    elif variant == "no_db":
        os.environ[md.MIOPEN_DB_ENV] = "0"
        res["immediate"] = ds._enable_miopen_immediate(None)
        res["install"] = md.install_for_pipe(pipe, None, log)
        res["env_at_first_conv"] = os.environ.get(md.USER_DB_ENV)
    res["env_after_install"] = os.environ.get(md.USER_DB_ENV)
    res["miopen_immediate"] = bool(getattr(torch.backends.miopen, "immediate", None))

    from diffusers import AutoencoderKLWan

    t0 = time.perf_counter()
    vae = AutoencoderKLWan.from_pretrained(WAN_REPO, subfolder = "vae", torch_dtype = torch.bfloat16).to("cuda")
    vae.eval()
    res["load_s"] = time.perf_counter() - t0
    g = torch.Generator(device = "cpu").manual_seed(0)
    lat = torch.randn(1, 48, 31, 44, 80, generator = g).to("cuda", torch.bfloat16)
    db_dir = Path(res["env_after_install"]) if res.get("env_after_install") else None
    before = {p.name: p.stat().st_size for p in db_dir.iterdir()} if db_dir and db_dir.is_dir() else {}
    _sync(torch)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = vae.decode(lat, return_dict = False)[0]
    _sync(torch)
    res["decode_s"] = time.perf_counter() - t0
    res["out_shape"] = list(out.shape)
    o = out.float().clamp(-1, 1)
    res["finite"] = bool(torch.isfinite(o).all())
    res["out_sha"] = hashlib.sha256(out.contiguous().view(torch.uint16).cpu().numpy().tobytes()).hexdigest()[:16]
    after = {p.name: p.stat().st_size for p in db_dir.iterdir()} if db_dir and db_dir.is_dir() else {}
    res["db_files_before"] = before
    res["db_files_after"] = after
    res["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return res


# ---------------------------------------------------------------- driver
def _run_child(checkout: Path, args: list, timeout: float, tmp: Path, tag: str) -> dict:
    out = tmp / f"child_{tag}.json"
    cmd = [sys.executable, str(HERE), "--child", *args, "--checkout", str(checkout), "--out", str(out)]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output = True, text = True, timeout = timeout, encoding = "utf-8",
                           errors = "replace")
        rc, tail = p.returncode, (p.stdout + p.stderr)[-2500:]
    except subprocess.TimeoutExpired as exc:
        rc, tail = "TIMEOUT", str(exc)[-500:]
    rec = {"rc": rc, "wall_s": time.perf_counter() - t0}
    if out.exists():
        try:
            rec["data"] = json.loads(out.read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            rec["read_error"] = repr(exc)
    if rc != 0:
        rec["tail"] = tail
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default = None)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--tasks", default = "widehead,fp8pitch")
    ap.add_argument("--miopen-reps", type = int, default = 2)
    ap.add_argument("--child", nargs = "*", default = None)
    a = ap.parse_args()
    if a.child is not None:
        kind, *rest = a.child
        try:
            if kind == "widehead":
                data = child_widehead(a.checkout, int(rest[0]), rest[1])
            elif kind == "fp8pitch":
                data = child_fp8pitch(a.checkout, rest[0])
            elif kind == "hostclock":
                data = child_hostclock(a.checkout)
            elif kind == "miopen":
                data = child_miopen(a.checkout, rest[0])
            else:
                raise ValueError(kind)
        except Exception:  # noqa: BLE001
            data = {"error": traceback.format_exc()[-3000:]}
        _w(a.out, data)
        return 0

    tmp = a.out.parent / f"a8r10_{a.state or 'x'}"
    tmp.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": a.state, "platform": sys.platform, "tasks": {},
                 "env": {k: os.environ.get(k) for k in ("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL",
                                                         "PYTORCH_TUNABLEOP_ENABLED", "MIOPEN_USER_DB_PATH",
                                                         "MIOPEN_FIND_MODE", "HIP_VISIBLE_DEVICES")}}
    try:
        import torch
        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        obs["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if torch.cuda.is_available() else None
    except Exception as exc:  # noqa: BLE001
        obs["torch_error"] = repr(exc)
    tasks = [t for t in a.tasks.split(",") if t]
    for t in tasks:
        t0 = time.perf_counter()
        if t == "widehead":
            obs["tasks"][t] = {f"{d}_{c}": _run_child(a.checkout, ["widehead", str(d), c], 300, tmp, f"wh_{d}_{c}")
                               for d in (256, 384, 512) for c in ("studio", "default", "flash", "efficient")}
        elif t == "fp8pitch":
            obs["tasks"][t] = {f: _run_child(a.checkout, ["fp8pitch", f], 900, tmp, f"fp8_{f}") for f in ("fp8", "int8")}
        elif t == "hostclock":
            obs["tasks"][t] = _run_child(a.checkout, ["hostclock"], 900, tmp, "hostclock")
        elif t == "miopen":
            seq = ["wan_first"] + ["conv_first"] * a.miopen_reps
            if a.state == "base":
                seq = ["wan_first", "conv_first", "no_db"] + ["conv_first"] * (a.miopen_reps - 1)
            obs["tasks"][t] = [_run_child(a.checkout, ["miopen", v], 1500, tmp, f"miopen_{i}_{v}")
                               for i, v in enumerate(seq)]
        obs["tasks"].setdefault(t, {})
        obs.setdefault("task_wall_s", {})[t] = time.perf_counter() - t0
        _w(a.out, obs)
    _w(a.out, obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
