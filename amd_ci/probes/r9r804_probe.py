#!/usr/bin/env python3
"""Probe (codex r9 round 8, r8-04): ROCm Triton Conv3d weight-pack cache keyed by address/layout/version/block can
return a stale pack after a VAE weight moves device -> CPU -> device. Observe only, writes JSON to --out.

Head state only (the base state records its environment). Real Wan 2.2 TI2V-5B VAE (public, bf16) with Studio's
diffusion_rocm_triton_conv3d.install(), inline compile (prebuild off). Fresh processes per arm, base tree (sibling
checkout) and head tree:
  check arms (B, H): decodes with pack-validation hooks across three parks (plain vae.to round trip; empty_cache plus
    an interleaved allocation; reverse-order per-parameter moves). Per park: pointer reuse (own old address, another
    same-shape weight's old address), cache hits, foreign-owner hits, hits whose pack differs from a fresh pack, and
    the decode output versus the output after clear_conv3d_weight_pack_caches().
  timed arms B H H B B H: cold decode, two warm decodes, plain park, post-park decode, warm decode; hit counters only.

  python r9r804_probe.py --state head --checkout states/head --out obs_head.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")

ARM_CHILD = r'''
import json, os, statistics as st, sys, time, traceback
backend, check, out_path = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
os.chdir(backend); sys.path.insert(0, backend)
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
os.environ["UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_PREBUILD"] = "0"
obs = {"check": check}
def save():
    open(out_path, "w", encoding = "utf-8").write(json.dumps(obs, default = str))
try:
    import torch
    from core.inference import diffusion_rocm_triton_conv3d as R
    from core.inference.rocm_triton_conv3d import _prepack as P
    obs.update({"tree": os.path.realpath(P.__file__), "torch": torch.__version__, "hip": torch.version.hip,
                "platform": sys.platform, "arch": torch.cuda.get_device_properties(0).gcnArchName,
                "key_fields": len(P._pack_cache_key(torch.nn.Parameter(torch.zeros(2, 2, 3, 3, 3)), 64))})
    C = {"get": 0, "hit": 0, "foreign_hit": 0, "bad_hit": 0, "packs": 0}
    _get = P._LRUPackCache.get
    def get(self, key):
        e = _get(self, key)
        C["get"] += 1
        C["hit"] += e is not None
        return e
    P._LRUPackCache.get = get
    if check:
        _gm = P._get_or_make_pack
        def gm(cache, weight, block, packer):
            if weight.is_inference():
                return _gm(cache, weight, block, packer)
            e = cache._d.get(P._pack_cache_key(weight, block))
            src = e[0]() if e is not None else None
            r = _gm(cache, weight, block, packer)
            if e is not None and src is not None:
                fresh = packer(weight, block)[0]
                if src is not weight:
                    C["foreign_hit"] += 1
                if not torch.equal(r[0], fresh):
                    C["bad_hit"] += 1
            C["packs"] += 1
            return r
        P._get_or_make_pack = gm
    from diffusers import AutoencoderKLWan
    t = time.time()
    vae = AutoencoderKLWan.from_pretrained("Wan-AI/Wan2.2-TI2V-5B-Diffusers", subfolder = "vae",
                                           torch_dtype = torch.bfloat16).to("cuda").eval()
    obs["load_s"] = round(time.time() - t, 1)
    obs["installed"] = R.install(vae)
    convs = [(n, m) for n, m in vae.named_modules() if isinstance(m, torch.nn.Conv3d)]
    obs["n_conv3d"] = len(convs)
    g = torch.Generator(device = "cuda").manual_seed(7)
    z = torch.randn(1, 48, 3, 22, 40, generator = g, device = "cuda", dtype = torch.bfloat16)
    decs = []
    def decode(tag):
        c0, r0 = dict(C), dict(R.COUNTS)
        torch.cuda.synchronize(); t = time.perf_counter()
        with torch.no_grad():
            y = vae.decode(z).sample
        torch.cuda.synchronize()
        rec = {"tag": tag, "s": round(time.perf_counter() - t, 3), **{k: C[k] - c0[k] for k in C},
               "routed": R.COUNTS["routed"] - r0["routed"],
               "fallback": {k: R.COUNTS[k] - r0[k] for k in R.COUNTS if k.startswith("fallback") and R.COUNTS[k] - r0[k]}}
        decs.append(rec); obs["decodes"] = decs; save()
        return y.float()
    def ptrs():
        return {n: (m.weight.data_ptr(), tuple(m.weight.shape)) for n, m in convs}
    parks = []
    def park(kind):
        before = ptrs()
        if kind == "plain":
            vae.to("cpu"); vae.to("cuda")
        elif kind == "perturbed":
            vae.to("cpu"); torch.cuda.empty_cache()
            hold = torch.empty(37 << 20, dtype = torch.uint8, device = "cuda")
            vae.to("cuda"); del hold
        elif kind == "reverse":
            ps = list(vae.parameters()) + list(vae.buffers())
            for p in ps:
                p.data = p.data.to("cpu")
            torch.cuda.empty_cache()
            for p in reversed(ps):
                p.data = p.data.to("cuda")
        torch.cuda.synchronize()
        after = ptrs()
        old = {}
        for n, (p, s) in before.items():
            old.setdefault((p, s), n)
        own = sum(after[n][0] == before[n][0] for n in after)
        other = sum(1 for n, (p, s) in after.items() if p != before[n][0] and (p, s) in old)
        rec = {"kind": kind, "own_ptr": own, "other_same_shape_ptr": other, "n": len(after)}
        parks.append(rec); obs["parks"] = parks; save()
        return rec
    def cmp(a, b):
        return {"equal": bool(torch.equal(a, b)), "max_abs": float((a - b).abs().max())}
    decode("cold")
    ref = decode("warm1")
    decode("warm2")
    res = []
    kinds = ["plain", "perturbed", "reverse"] if check else ["plain"]
    for kind in kinds:
        park(kind)
        y = decode("post_park_" + kind)
        if check:
            P.clear_conv3d_weight_pack_caches()
            f = decode("fresh_" + kind)
            res.append({"kind": kind, "cached_vs_fresh": cmp(y, f), "fresh_vs_ref": cmp(f, ref), "cached_vs_ref": cmp(y, ref)})
            obs["compare"] = res; save()
    decode("warm_end")
    obs["ok"] = True
except BaseException as exc:
    obs["error"] = repr(exc)[:2000]
    obs["traceback"] = traceback.format_exc()[-5000:]
save()
'''


def child(code: str, args: list, work: Path, tag: str, timeout: int = 2400, foreign: bool = False) -> dict:
    out = work / f"{tag}.json"
    script = work / f"{tag}_child.py"
    script.write_text(code, encoding = "utf-8")
    env = dict(os.environ)
    for k in TOKEN_VARS:
        env.pop(k, None)
    if foreign:
        env.pop("PYTHONPATH", None)
        env.pop("AMD_CI_AUDIT_DIR", None)
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-u", str(script), *args, str(out)], capture_output = True, text = True,
                           encoding = "utf-8", errors = "replace", env = env, timeout = timeout)
        rc, tail = r.returncode, (r.stdout + r.stderr)[-3000:]
    except subprocess.TimeoutExpired:
        rc, tail = "timeout", ""
    rec = {"tag": tag, "rc": rc, "wall": round(time.time() - t0, 1), "tail": tail}
    try:
        rec.update(json.loads(out.read_text(encoding = "utf-8")))
    except Exception as exc:  # noqa: BLE001
        rec["error"] = f"no result: {exc}"[:300]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--order", default = "BHHBBH")
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    backend = str(Path(a.checkout).resolve() / "studio" / "backend")
    work = out.parent / f"r9r804_{a.state}"
    work.mkdir(parents = True, exist_ok = True)
    order = "" if a.order == "none" else a.order
    obs: dict = {"state": a.state, "platform": sys.platform, "order": order}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    try:
        import torch
        obs["torch"], obs["hip"] = torch.__version__, getattr(torch.version, "hip", None)
        obs["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if obs["gpu"] else None
    except Exception as exc:  # noqa: BLE001
        obs["env_error"] = repr(exc)[:500]
    save()
    if a.state == "head":
        base_tree = str(Path(a.checkout).resolve().parent / "base" / "studio" / "backend")
        os.environ["HF_HOME"] = str(Path(os.environ.get("RUNNER_TEMP") or out.parent) / "r9r804_hf")
        os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
        os.environ.pop("CI", None)
        trees = {"B": base_tree, "H": backend}
        obs["arms"] = []
        plan = [("B", "check"), ("H", "check")] + [(v, "timed") for v in order]
        for i, (v, rnd) in enumerate(plan):
            r = child(ARM_CHILD, [trees[v], "1" if rnd == "check" else "0"], work, f"arm{i:02d}_{v}", foreign = v == "B")
            r.update({"variant": v, "round": rnd})
            obs["arms"].append(r)
            save()
            if i == 0 and not r.get("ok"):
                obs["stopped"] = "first arm failed"
                break
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
