#!/usr/bin/env python3
"""Probe: native RDNA W8A8 merged projection GEMMs on gfx1151 (a7 48-1 H3 fused to_qkv, 48-2 Krea-2 qkvg + gate/up,
46-1 FLUX.3 Klein qkv + linear_in). Observes only (criteria/rmq.py); JSON to --out, never stdout.

Every arm is a fresh child process that loads Studio's own DiffusionBackend / VideoBackend from this checkout with
Studio defaults (Auto) unless the task says otherwise, then renders. The first render (image) or clip (video) runs
with rdna._rotq_launch / rdna._mm_launch wrapped (call counts: the custom ops call these module globals at runtime,
eager and compiled alike) and is the "first image" timing; the wrappers are then removed, peak stats reset, and the
timed renders run with a synchronized transformer pre-hook (per-call ms). Structure census after load: RDNA rotated
Linears, fused H3 to_qkv modules, merged Krea-2 / Klein records. Same prompt + seed everywhere: every image / clip of
a task must hash the same across arms and states.

Plan items: <task>:<arm>[:<timed>]  task in h3i | h3v | krea2 | klein; arm on | kill (this task's patch switch = 0)
| warm (untimed cache warm-up: one short render, not judged). Windows: the standby list is purged before every
child (fresh processes start from the same memory state; outputs/h3v_win_bimodal), result recorded per child.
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
PROMPT = "A red fox sitting in a snowy forest at dawn, soft golden light, detailed fur, photograph"
VPROMPT = "A red fox trots through a snowy forest at dawn, soft golden light, the camera tracks it slowly"
SEED = 1234
TASKS = {
    "h3i": {"model": "MiniMaxAI/MiniMax-H3-Image", "kind": "image", "kw": {}, "w": 1024, "h": 1024},
    "krea2": {"model": "krea/Krea-2-Turbo", "kind": "image", "kw": {"transformer_quant": "int8"}, "w": 1024, "h": 1024},
    "klein": {"model": "black-forest-labs/flux-3-image-klein", "kind": "image", "kw": {}, "w": 1024, "h": 1024},
    "h3v": {"model": "MiniMaxAI/MiniMax-H3", "kind": "video", "kw": {}, "w": 864, "h": 480, "frames": 124,
            "fps": 24, "steps": 20},
}
KILL_ENV = {
    "h3i": "UNSLOTH_H3_FUSED_QKV_RDNA",
    "h3v": "UNSLOTH_H3_FUSED_QKV_RDNA",
    "krea2": "UNSLOTH_DIFFUSION_KREA2_RDNA_MERGED",
    "klein": "UNSLOTH_DIFFUSION_FLUX3_RDNA_MERGED",
}


def _w(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, indent = 1, default = str), encoding = "utf-8")


def _scalar(st: dict) -> dict:
    keep = ("transformer_quant", "text_encoder_quant", "speed_optims", "attention_backend", "offload_policy",
            "memory_mode", "speed_mode", "family", "repo_id", "base_repo")
    return {k: (st or {}).get(k) for k in keep}


def _h(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:20]


def _arr_bytes(x) -> bytes:
    import numpy as np

    try:
        import torch

        if torch.is_tensor(x):
            return x.detach().float().cpu().numpy().tobytes()
    except Exception:  # noqa: BLE001
        pass
    if isinstance(x, (list, tuple)):
        return b"".join(_arr_bytes(e) for e in x)
    if hasattr(x, "tobytes") and not isinstance(x, np.ndarray):
        return x.tobytes()
    return np.asarray(x).tobytes()


def census(tr) -> dict:
    out: dict = {}
    try:
        from core.inference import diffusion_int8_gemm as gemm

        out["rdna_rotated_linears"] = sum(1 for m in tr.modules() if gemm.rdna_native_rotated(m))
    except Exception as exc:  # noqa: BLE001
        out["census_error"] = repr(exc)
    try:
        out["fused_to_qkv"] = sum(1 for m in tr.modules() if getattr(m, "fused_projections", False)
                                  and getattr(m, "to_qkv", None) is not None)
        from core.inference import diffusion_int8_gemm as gemm

        out["fused_to_qkv_rdna"] = sum(1 for m in tr.modules() if getattr(m, "fused_projections", False)
                                       and gemm.rdna_native_rotated(getattr(m, "to_qkv", None)))
    except Exception as exc:  # noqa: BLE001
        out["fused_error"] = repr(exc)
    for mod, fn in (("video_minimax_h3_attn", None), ("diffusion_krea2_prefix_kv", "rdna_merged_count"),
                    ("diffusion_flux_convrot_fused", "rdna_merged_count")):
        m = sys.modules.get(f"core.inference.{mod}")
        if m is None:
            continue
        if mod == "video_minimax_h3_attn":
            out["h3_fused_qkv_stats"] = dict(getattr(m, "FUSED_QKV_STATS", {}) or {})
            continue
        f = getattr(m, fn, None)
        if f is not None:
            try:
                out[f"{mod}.{fn}"] = f(tr)
            except Exception as exc:  # noqa: BLE001
                out[f"{mod}.{fn}"] = repr(exc)
        calls = getattr(m, "_CALLS", None)
        if isinstance(calls, dict):
            out[f"{mod}._CALLS"] = {k: (v[0] if isinstance(v, list) else v) for k, v in calls.items()}
    try:
        from core.inference import diffusion_native_w8a8_rdna as rdna

        out["rdna_broken"] = rdna._STATE.get("broken")
    except Exception:  # noqa: BLE001
        pass
    return out


def _mem() -> dict:
    import torch

    return {"alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3)}


def child(checkout: Path, task: str, arm: str, timed: int, out: Path) -> dict:
    be = str(checkout / "studio" / "backend")
    sys.path.insert(0, be)
    spec = TASKS[task]
    res: dict = {"task": task, "arm": arm, "renders": [], "errors": [], "kill_env": os.environ.get(KILL_ENV[task])}

    def dump():
        _w(out, res)

    import torch

    t0 = time.time()
    captured: dict = {}
    if spec["kind"] == "video":
        from core.inference import video as V

        orig = V.VideoBackend._encode_mp4

        def grab(video_frames, fps, audio, pipe, **k):
            captured["frames"], captured["audio"] = video_frames, audio
            return orig(video_frames, fps, audio, pipe, **k)

        V.VideoBackend._encode_mp4 = staticmethod(grab)
        eng = V.VideoBackend()
    else:
        from core.inference.diffusion import DiffusionBackend

        eng = DiffusionBackend()
    from core.inference.diffusion_families import default_generation_params

    eng.begin_load(spec["model"], local_files_only = False, **spec["kw"])
    while True:
        p = eng.load_progress() or {}
        if p.get("phase") == "ready":
            break
        if p.get("phase") == "error":
            raise RuntimeError(f"load failed: {p.get('error')}")
        if time.time() - t0 > 5400:
            raise TimeoutError(str(p))
        time.sleep(0.25)
    res["load_s"] = round(time.time() - t0, 2)
    st = eng.status() or {}
    res["status"] = _scalar(st)
    try:
        res["resolved_quant"] = (st.get("resolved") or {}).get("transformer_quant")
    except Exception:  # noqa: BLE001
        pass
    res["load_peak"] = _mem()
    pipe = eng._state.pipe
    tr = pipe.transformer
    res["census"] = census(tr)
    res["n_blocks"] = len(getattr(tr, "transformer_blocks", []) or [])
    dump()

    if spec["kind"] == "video":
        steps, guidance = spec["steps"], None
    else:
        steps, guidance = default_generation_params(spec["model"])
    if arm.startswith("warm"):
        steps = 2 if spec["kind"] == "video" else steps
    res["steps"], res["guidance"] = steps, guidance

    from core.inference import diffusion_native_w8a8_rdna as rdna

    counts = {"rotq": 0, "mm": 0}
    orig_rotq, orig_mm = rdna._rotq_launch, rdna._mm_launch

    def rotq(*a, **k):
        counts["rotq"] += 1
        return orig_rotq(*a, **k)

    def mm(*a, **k):
        counts["mm"] += 1
        return orig_mm(*a, **k)

    rdna._rotq_launch, rdna._mm_launch = rotq, mm
    marks: list = []

    def pre(_m, _a, _k = None):
        torch.cuda.synchronize()
        marks.append(time.perf_counter())

    n = 1 if arm.startswith("warm") else 1 + timed
    for i in range(n):
        if i == 1:
            rdna._rotq_launch, rdna._mm_launch = orig_rotq, orig_mm
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        hook = tr.register_forward_pre_hook(pre)
        c0 = dict(counts)
        marks.clear()
        captured.clear()
        torch.cuda.synchronize()
        t = time.perf_counter()
        if spec["kind"] == "video":
            g = eng.generate(prompt = VPROMPT, negative_prompt = None, width = spec["w"], height = spec["h"],
                             num_frames = spec["frames"], fps = spec["fps"], steps = steps, guidance = guidance,
                             seed = SEED)
        else:
            g = eng.generate(prompt = PROMPT, negative_prompt = None, width = spec["w"], height = spec["h"],
                             steps = steps, guidance = guidance, seed = SEED)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t
        hook.remove()
        rec = {"i": i, "wall_s": round(wall, 3), "since_start_s": round(time.time() - t0, 2)}
        if spec["kind"] == "video":
            rec["sha"] = _h(_arr_bytes(captured.get("frames"))) if captured.get("frames") is not None else None
            rec["audio_sha"] = _h(_arr_bytes(captured.get("audio"))) if captured.get("audio") is not None else None
            rec["mp4_sha"] = _h(g.get("mp4_bytes") or b"")
        else:
            img = g["images"][0]
            rec["sha"] = _h(img.tobytes())
            rec["size"] = list(img.size)
        if i == 0:
            rec["rdna_calls"] = {k: counts[k] - c0[k] for k in counts}
        d = [(b - a) * 1000 for a, b in zip(marks, marks[1:])]
        rec["tr_calls"] = len(marks)
        if d:
            rec["step_ms"] = [round(x, 2) for x in d]
            s = sorted(d)
            rec["step_ms_median"] = round(s[len(s) // 2], 2)
        res["renders"].append(rec)
        dump()
    rdna._rotq_launch, rdna._mm_launch = orig_rotq, orig_mm
    res["steady_peak"] = _mem()
    res["census_after"] = census(tr)
    res["total_s"] = round(time.time() - t0, 2)
    try:
        eng.unload()
    except Exception:  # noqa: BLE001
        pass
    return res


def purge_standby() -> dict:
    """Windows: empty the standby list (NtSetSystemInformation SystemMemoryListInformation, MemoryPurgeStandbyList)."""
    if sys.platform != "win32":
        return {"skipped": "not windows"}
    try:
        import ctypes
        from ctypes import wintypes

        adv = ctypes.WinDLL("advapi32", use_last_error = True)
        k32 = ctypes.WinDLL("kernel32", use_last_error = True)
        ntdll = ctypes.WinDLL("ntdll")

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        class TP(ctypes.Structure):
            _fields_ = [("Count", wintypes.DWORD), ("Luid", LUID), ("Attr", wintypes.DWORD)]

        tok = wintypes.HANDLE()
        adv.OpenProcessToken(k32.GetCurrentProcess(), 0x0020 | 0x0008, ctypes.byref(tok))
        luid = LUID()
        adv.LookupPrivilegeValueW(None, "SeProfileSingleProcessPrivilege", ctypes.byref(luid))
        tp = TP(1, luid, 0x2)
        adv.AdjustTokenPrivileges(tok, False, ctypes.byref(tp), 0, None, None)
        cmd = ctypes.c_int(4)
        stt = ntdll.NtSetSystemInformation(80, ctypes.byref(cmd), ctypes.sizeof(cmd))
        return {"ntstatus": int(stt) & 0xFFFFFFFF, "ok": int(stt) == 0}
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}


def _avail_gib() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().available / 2**30, 1)
    except Exception:  # noqa: BLE001
        return None


def _run_child(checkout: Path, item: dict, tmp: Path, tag: str, timeout: float, home: Path) -> dict:
    out = tmp / f"child_{tag}.json"
    cmd = [sys.executable, str(HERE), "--child", item["task"], item["arm"], str(item["timed"]),
           "--checkout", str(checkout), "--out", str(out)]
    env = dict(os.environ)
    env["UNSLOTH_STUDIO_HOME"] = str(home)
    if item["arm"] in ("kill", "warmkill"):
        env[KILL_ENV[item["task"]]] = "0"
    rec = {"task": item["task"], "arm": item["arm"], "avail_before_purge_gib": _avail_gib()}
    rec["purge"] = purge_standby()
    rec["avail_at_start_gib"] = _avail_gib()
    t0 = time.perf_counter()
    log = tmp / f"child_{tag}.log"
    try:
        with open(log, "w", encoding = "utf-8", errors = "replace") as fh:
            p = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, timeout = timeout, env = env)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        rc = "TIMEOUT"
    rec.update({"rc": rc, "wall_s": round(time.perf_counter() - t0, 1), "log": log.name})
    if out.exists():
        try:
            rec["data"] = json.loads(out.read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            rec["read_error"] = repr(exc)
    if rc != 0 or not (rec.get("data") or {}).get("renders"):
        try:
            rec["tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-4000:]
        except Exception:  # noqa: BLE001
            pass
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default = None)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--base-plan", default = "")
    ap.add_argument("--head-plan", default = "")
    ap.add_argument("--timed", type = int, default = 2)
    ap.add_argument("--tag", default = "p1")
    ap.add_argument("--home", default = os.environ.get("RMQ_HOME", ""))
    ap.add_argument("--child-timeout", type = float, default = 4800)
    ap.add_argument("--child", nargs = "*", default = None)
    a = ap.parse_args()
    if a.child is not None:
        task, arm, timed = a.child[:3]
        try:
            data = child(a.checkout, task, arm, int(timed), a.out)
        except Exception:  # noqa: BLE001
            data = json.loads(a.out.read_text(encoding = "utf-8")) if a.out.exists() else {}
            data.setdefault("errors", []).append(traceback.format_exc()[-4000:])
        _w(a.out, data)
        return 0

    tmp = a.out.parent / f"rmq_{a.tag}_{a.state or 'x'}"
    tmp.mkdir(parents = True, exist_ok = True)
    work = os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP")
    root = Path(a.home) if a.home else (Path(work) / "rmq_home" if work else a.out.parent.parent / "rmq_home")
    # one model cache for every state and pass (downloaded once, read by every arm)
    os.environ.setdefault("HF_HOME", str(root / "hf_home"))
    # ONE Studio home for both states: its cached races (ROCm flash vs native SDPA, INT8 attention, tile races) are
    # near coin flips, so per-state homes made base and head run different attention kernels (other bytes, other
    # speed) whatever the patch did. The first warm-up decides, every later arm of either tree reads the same answer.
    home = root / "studio_home_shared"
    home.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": a.state, "tag": a.tag, "platform": sys.platform, "runs": [],
                 "env": {k: os.environ.get(k) for k in ("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "HF_HOME",
                                                         "HIP_VISIBLE_DEVICES")}, "studio_home": str(home)}
    try:
        import torch

        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    except Exception as exc:  # noqa: BLE001
        obs["torch_error"] = repr(exc)
    plan = a.head_plan if a.state == "head" else a.base_plan
    items = []
    for tok in [t for t in plan.split(",") if t]:
        task, arm, *rest = tok.split(":")
        items.append({"task": task, "arm": arm, "timed": int(rest[0]) if rest else a.timed})
    obs["plan"] = items
    _w(a.out, obs)
    for i, it in enumerate(items):
        rec = _run_child(a.checkout, it, tmp, f"{i}_{it['task']}_{it['arm']}", a.child_timeout, home)
        rec["order"] = i
        obs["runs"].append(rec)
        _w(a.out, obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
