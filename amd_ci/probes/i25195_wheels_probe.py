#!/usr/bin/env python3
"""Probe: torch SDPA at head dims 256 / 384 / 512 on gfx1151 Linux, one venv per ROCm torch wheel. Observes only.

--wheels "label|spec|index" (";" separated). Every wheel gets its own venv under $RUNNER_TEMP, then child processes:
  accept    which backends torch offers per head dim, with and without the AOTriton experimental switch
  forward   VAE shape (1 head, no mask), causal, GQA expanded and enable_gqa; bf16 / fp16 / fp32; flash, efficient,
            math and default dispatch; relative L2 error against float64 math
  backward  the same error for dq / dk / dv
JSON to --out only.
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

OPS = ("_scaled_dot_product_flash_attention", "_scaled_dot_product_efficient_attention",
       "_scaled_dot_product_attention_math", "_scaled_dot_product_cudnn_attention",
       "_scaled_dot_product_fused_attention_overrideable")


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent = 1, default = str), encoding = "utf-8")


def ref64(torch, q, k, v, causal, rows = 2048):
    q, k, v = q.double(), k.double(), v.double()
    if k.shape[1] != q.shape[1]:
        g = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
    S = q.shape[-2]
    outs = []
    for i in range(0, S, rows):
        a = (q[..., i:i + rows, :] @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5
        if causal:
            r = torch.arange(i, min(S, i + rows), device = q.device)[:, None]
            a = a.masked_fill(torch.arange(S, device = q.device)[None] > r, float("-inf"))
        outs.append(a.softmax(-1) @ v)
        del a
    return torch.cat(outs, -2)


def err(torch, got, want):
    g = got.double()
    if not bool(torch.isfinite(g).all()):
        return "nonfinite"
    return float(f"{float((g - want).norm() / want.norm()):.3e}")


def shapes(name, S, d):
    return {"vae": ((1, 1, S, d), (1, 1, S, d), False, False),
            "causal": ((1, 8, S, d), (1, 8, S, d), True, False),
            "gqa": ((1, 8, S, d), (1, 1, S, d), True, True)}[name]


def child(task, out):
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.profiler import ProfilerActivity, profile
    res = {"torch": torch.__version__, "hip": torch.version.hip, "gpu": torch.cuda.is_available(), "rows": []}
    p = torch.cuda.get_device_properties(0)
    res["arch"], res["device"] = getattr(p, "gcnArchName", None), p.name
    dump(out, res)
    B = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION, "math": SDPBackend.MATH}
    D = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if task == "accept":
        cb = torch.backends.cuda
        for d in (128, 256, 257, 320, 384, 512, 640, 1024):
            q = torch.zeros(1, 1, 64, d, device = "cuda", dtype = torch.bfloat16)
            try:
                a = cb.SDPAParams(q, q, q, None, 0.0, False, False)
                res["rows"].append({"d": d, "flash": bool(cb.can_use_flash_attention(a, False)),
                                    "efficient": bool(cb.can_use_efficient_attention(a, False))})
            except Exception as e:
                res["rows"].append({"d": d, "error": str(e)[:200]})
        return dump(out, res)
    grad = task == "backward"
    cases = []
    for shape, seqs in (("vae", (256, 4096) if grad else (256, 4096, 15552)), ("causal", (256, 1024) if grad else (256, 4096)),
                        ("gqa", (256, 1024) if grad else (256, 4096))):
        for S in seqs:
            for d in (256, 384, 512):
                for dt in ("bf16", "fp16", "fp32"):
                    cases.append((shape, S, d, dt))
    for shape, S, d, dt in cases:
        row = {"shape": shape, "S": S, "d": d, "dtype": dt}
        try:
            g = torch.Generator().manual_seed(S + d)
            qs, ks, causal, gqa = shapes(shape, S, d)
            q, k, v = (torch.randn(s, generator = g).to("cuda", D[dt]) for s in (qs, ks, ks))
            ct = torch.randn(qs, generator = g).to("cuda", D[dt])
            kw = {"is_causal": causal, **({"enable_gqa": True} if gqa else {})}
            if grad:
                a = [t.double().requires_grad_() for t in (q, k, v)]
                want = [ref64(torch, *a, causal, rows = 1 << 30)]
                want += list(torch.autograd.grad(want[0], a, ct.double()))
                want = [w.detach() for w in want]
            else:
                with torch.no_grad():
                    want = [ref64(torch, q, k, v, causal)]
            for name in ("flash", "efficient", "math", "default"):
                try:
                    def run():
                        if not grad:
                            with torch.no_grad():
                                return [F.scaled_dot_product_attention(q, k, v, **kw)]
                        b = [t.detach().clone().requires_grad_() for t in (q, k, v)]
                        o = F.scaled_dot_product_attention(*b, **kw)
                        return [o.detach(), *torch.autograd.grad(o, b, ct)]
                    if name == "default":
                        with profile(activities = [ProfilerActivity.CPU]) as prof:
                            got = run()
                        row["default_op"] = sorted({e.name.split("::")[-1] for e in prof.events() if e.name.split("::")[-1] in OPS})
                    else:
                        with sdpa_kernel([B[name]]):
                            got = run()
                    torch.cuda.synchronize()
                    e = [err(torch, a_, b_) for a_, b_ in zip(got, want)]
                    row[name] = e if grad else e[0]
                    del got
                except Exception as ex:
                    s = str(ex)
                    row[name] = "refused" if "No available kernel" in s else f"ERR {type(ex).__name__}: {s[:160]}"
            if shape == "vae" and S == 15552 and d == 512 and not grad:
                with torch.no_grad():
                    for name in ("default", "math"):
                        ts = []
                        for _ in range(5):
                            torch.cuda.synchronize(); t0 = time.perf_counter()
                            if name == "math":
                                with sdpa_kernel([B["math"]]):
                                    F.scaled_dot_product_attention(q, k, v)
                            else:
                                F.scaled_dot_product_attention(q, k, v)
                            torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
                        row[f"{name}_ms"] = round(sorted(ts)[2], 1)
            del q, k, v, ct, want
        except Exception as ex:
            row["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
        torch.cuda.empty_cache()
        res["rows"].append(row)
        dump(out, res)


def make_venv(root, label, spec, index):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PIP_CONSTRAINT", "UV_CONSTRAINT", "VIRTUAL_ENV")}
    uv = shutil.which("uv")
    if not uv:
        boot = root / "boot"
        if not boot.exists():
            subprocess.run([sys.executable, "-m", "venv", str(boot)], check = True, env = env)
            subprocess.run([str(boot / "bin/pip"), "install", "-q", "uv"], check = True, env = env)
        uv = str(boot / "bin/uv")
    env["UV_CACHE_DIR"] = str(root / "uvc")
    dest = root / label
    subprocess.run([uv, "venv", "--no-config", "-q", "--python", "3.12", str(dest)], check = True, env = env)
    py = str(dest / "bin/python")
    r = subprocess.run([uv, "pip", "install", "--no-config", "--python", py, "--index-url", index, "--extra-index-url",
                        "https://pypi.org/simple", "--index-strategy", "unsafe-best-match", *spec.split(), "numpy"],
                       env = env, capture_output = True, text = True, errors = "replace")
    shutil.rmtree(root / "uvc", ignore_errors = True)
    if r.returncode:
        raise RuntimeError("install: " + r.stderr[-1500:])
    return py, env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default = ""); ap.add_argument("--checkout", default = "")
    ap.add_argument("--out", required = True); ap.add_argument("--wheels", default = "")
    ap.add_argument("--child", default = "")
    a = ap.parse_args()
    if a.child:
        return child(a.child, a.out)
    res = {"state": a.state, "wheels": {}}
    if a.state != "base":
        res["_skipped"] = ["torch only: nothing differs at this state"]
        dump(a.out, res); return
    root = Path(os.environ.get("RUNNER_TEMP") or os.environ["AMD_CI_WORK"]) / "i25195"
    root.mkdir(parents = True, exist_ok = True)
    for w in a.wheels.split(";"):
        label, spec, index = w.split("|")
        got = res["wheels"][label] = {"spec": spec, "index": index}
        t0 = time.time()
        try:
            py, env = make_venv(root, label, spec, index)
            got["install_s"] = round(time.time() - t0)
            for task, switch in (("accept", None), ("accept", "1"), ("forward", "1"), ("backward", "1")):
                e = dict(env); e.pop("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", None)
                if switch:
                    e["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = switch
                name = f"{task}_{'exp' if switch else 'plain'}"
                o = root / f"{label}_{name}.json"
                t1 = time.time()
                try:
                    r = subprocess.run([py, __file__, "--out", str(o), "--child", task], env = e, timeout = 1800,
                                       capture_output = True, text = True, errors = "replace")
                    rc, tail = r.returncode, r.stderr[-800:]
                except subprocess.TimeoutExpired:
                    rc, tail = "timeout", ""
                got[name] = json.loads(o.read_text()) if o.is_file() else {}
                got[name].update(rc = rc, stderr = tail if rc else "", seconds = round(time.time() - t1))
                dump(a.out, res)
        except Exception as ex:
            got["error"] = f"{type(ex).__name__}: {ex}"[:1800]
        shutil.rmtree(root / label, ignore_errors = True)
        dump(a.out, res)


if __name__ == "__main__":
    sys.exit(main())
