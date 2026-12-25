#!/usr/bin/env python3
"""flash_attn one row per launch on gfx1151: outputs, gradients, torch.compile, and guided pictures (batch of 2 per step)."""
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--child", action = "store_true")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); tree = Path(os.path.abspath(a.checkout)) / "studio" / "backend"
r = {"state": a.state}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
if a.state != "head": r.update(skipped = True, done = True); save(); sys.exit(0)
if a.child:
    sys.path.insert(0, str(tree)); os.environ["FLASH_ATTENTION_TRITON_AMD_ENABLE"] = "TRUE"
    import torch
    from core.inference import diffusion_attention as att
    from flash_attn import flash_attn_func
    import flash_attn.flash_attn_interface as fi
    assert Path(att.__file__).resolve().is_relative_to(tree.resolve())
    gpu = fi.flash_attn_gpu; stock = gpu.fwd; launches = []
    def counted(q, *x, **k): launches.append(q.shape[0]); return stock(q, *x, **k)
    gpu.fwd = counted; r["module"] = gpu.__name__; r["cases"] = []
    def run(b, s, kv, h, d, grad):
        g = torch.Generator("cuda").manual_seed(0); mk = lambda n: torch.randn(b, n, h, d, generator = g, device = "cuda", dtype = torch.bfloat16).requires_grad_(grad)
        q, k, v = mk(s), mk(kv), mk(kv); launches.clear()
        with torch.set_grad_enabled(grad): o = flash_attn_func(q, k, v)
        n = list(launches)
        if grad: (o.float() ** 2).sum().backward()
        return [o.detach(), *([q.grad, k.grad, v.grad] if grad else [])], n, (q, k, v)
    shapes = [(b, s, kv, h, d, grad) for b in (1, 2, 3, 4) for s, kv, h, d in ((4160, 4160, 30, 128), (1000, 77, 10, 64), (333, 333, 8, 60)) for grad in (False, True)]
    want = [run(*c) for c in shapes]; assert att._install_rocm_flash_dispatch_guard() and att._install_rocm_flash_rows() and gpu.fwd is not counted
    comp = torch.compile(lambda q, k, v: flash_attn_func(q, k, v) * 2)
    for c, (w, wn, _) in zip(shapes, want):
        got, n, qkv = run(*c); b, grad = c[0], c[-1]
        x = {"case": c, "launches": n, "before": wn, "same": all(torch.equal(i, j) for i, j in zip(got, w))}
        if not grad:
            with torch.no_grad():
                x["as_alone"] = torch.equal(got[0], torch.cat([flash_attn_func(*(t[i:i + 1] for t in qkv)) for i in range(b)]))
                x["compiled"] = torch.equal(comp(*qkv), got[0] * 2)
        x["ok"] = x["same"] and n == ([b] if grad else [1] * b) and x.get("as_alone", True) and x.get("compiled", True); r["cases"].append(x)
        print(json.dumps(x), flush = True); save()
    r["done"] = True; save(); sys.exit(0)
rc = subprocess.run([sys.executable, __file__, "--child", "--state", "head", "--checkout", a.checkout, "--out", str(out)]).returncode
r = json.loads(out.read_text()) if out.exists() else {"state": "head"}; r["child_rc"] = rc; r["runs"] = []; save()
tmp = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "p26619"; tmp.mkdir(parents = True, exist_ok = True); hf = str(tmp / "hf")
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = hf, HF_HUB_CACHE = hf + "/hub", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", UNSLOTH_IS_PRESENT = "1", PYTHONUNBUFFERED = "1", PYTHONPATH = str(tree), UNSLOTH_DIFFUSION_ROCM_FLASH = "1")
for arm in ("on", "off"):
    e = dict(env, UNSLOTH_STUDIO_HOME = str(tmp / "home"), UNSLOTH_DIFFUSION_ROCM_FLASH_ROWS = "1" if arm == "on" else "0"); tag = f"z_{arm}"
    with open(out.parent / f"log_{tag}.txt", "w") as f:
        try: rc = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "p26619" / "arm.py"), "z", arm, str(out.parent), tag], env = e, cwd = tree, stdout = f, stderr = subprocess.STDOUT, timeout = 1500).returncode
        except subprocess.TimeoutExpired: rc = "timeout"
    jf = out.parent / f"{tag}.json"; x = json.loads(jf.read_text()) if jf.exists() else {"error": "no result"}; x["rc"] = rc; r["runs"].append(x); save(); print(tag, json.dumps(x.get("pics"))[:3000], x.get("error"), flush = True)
