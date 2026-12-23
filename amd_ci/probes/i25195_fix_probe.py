#!/usr/bin/env python3
"""Probe: heads wider than 256 on gfx1151 Linux through Unsloth's own paths (#25195), one ROCm torch. Observes only.

The Studio venv is hardlinked once per job; --swap "requirements|index" then puts another torch in the copy. Tasks:
  vae      the real FLUX.3 Klein VAE, 1152x864 photo: bf16 decode stock and as Studio patches it, the trainer's fp32
           encode, each against fp32 math; the decode-compile decision and the latent cache salt
  core     F.scaled_dot_product_attention after `import unsloth`: Gemma 4 shapes, forward and gradients, eager and compiled
  studio   the same behind the chat / training workers' guard, without unsloth
  g4       probes/i25195_g4_probe.py: Gemma 4 E2B forward (eager vs sdpa) and 20 LoRA steps
JSON to --out only.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

SDPA = "_scaled_dot_product_"
VAE_REPO = "unsloth/flux-3-image-klein-FP8"
PHOTO = ("huggingface/documentation-images", "diffusers/sdxl_reference_input_cat.jpg",
         "9a5332498b493c7a37c9dfc167b710bfe8ebcf9b")


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent = 1, default = str), encoding = "utf-8")


def sha(t):
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def ops(prof):
    return sorted({e.name.split("::")[-1] for e in prof.events() if e.name.split("::")[-1].startswith(SDPA)})


def rel(torch, got, want):
    g = got.detach().double()
    if not bool(torch.isfinite(g).all()):
        return "nonfinite"
    return float(f"{float((g - want).norm() / want.norm()):.3e}")


def junk(torch):
    """A kernel that writes nothing returns what its buffer held: make sure that is not an earlier right answer."""
    t = [torch.full((2**k,), 1000.0, device = "cuda") for k in range(16, 27)]
    del t


def facts(res):
    import torch
    res["torch"], res["hip"] = torch.__version__, torch.version.hip
    res["arch"] = torch.cuda.get_device_properties(0).gcnArchName


def task_kernels(res, checkout, which):
    if which == "core":
        import unsloth
        res["unsloth_file"] = unsloth.__file__
    else:
        os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
        sys.path.insert(0, os.path.join(checkout, "studio", "backend"))
        try:
            from core import _rocm_wide_head_sdpa as G
            res["installed"] = G.install_rocm_wide_head_sdpa_guard()
        except ImportError:
            from core import _rocm_windows_sdpa as G
            res["installed"] = G.install_windows_rocm_wide_head_sdpa_guard()
        res["guard_file"] = G.__file__
    import torch
    import torch.nn.functional as F
    from torch.profiler import ProfilerActivity, profile
    facts(res)

    def attend(q, k, v, mask, kw):
        return F.scaled_dot_product_attention(q, k, v, attn_mask = mask, **kw)

    rows = res["rows"] = []
    for d in (256, 512):
        for S in (256, 1024, 2048):
            for mk in ("causal", "mask"):
                for gqa in (False, True):
                    g = torch.Generator().manual_seed(S + d)
                    q = torch.randn(1, 8, S, d, generator = g).to("cuda", torch.bfloat16)
                    k, v = (torch.randn(1, 1, S, d, generator = g).to("cuda", torch.bfloat16) for _ in range(2))
                    ct = torch.randn(1, 8, S, d, generator = g).to("cuda", torch.bfloat16)
                    tri = torch.ones(S, S, dtype = torch.bool, device = "cuda").tril()
                    a = [t.double().requires_grad_() for t in (q, k, v)]
                    s = (a[0] @ a[1].transpose(-1, -2)) * d**-0.5
                    want = [s.masked_fill(~tri, float("-inf")).softmax(-1) @ a[2]]
                    want += torch.autograd.grad(want[0], a, ct.double())
                    want = [w.detach() for w in want]
                    del s
                    mask = tri[None, None] if mk == "mask" else None
                    kw = {"is_causal": mk == "causal", **({"enable_gqa": True} if gqa else {})}
                    for how in ("eager", "compiled") if S == 1024 else ("eager",):
                        row = {"d": d, "S": S, "mask": mk, "gqa": gqa, "how": how}
                        try:
                            fn = torch.compile(attend, fullgraph = True) if how == "compiled" else attend

                            def run():
                                b = [t.detach().clone().requires_grad_() for t in (q, k, v)]
                                kv = b[1:] if gqa else [t.expand(1, 8, S, d) for t in b[1:]]
                                junk(torch)
                                o = fn(b[0], *kv, mask, kw)
                                return [o.detach(), *torch.autograd.grad(o, b, ct)]

                            with profile(activities = [ProfilerActivity.CPU]) as prof:
                                got = run()
                            row["ops"], row["sha"] = ops(prof), [sha(t) for t in got]
                            row["err"] = [rel(torch, x, y) for x, y in zip(got, want)]
                            ts = []
                            with torch.no_grad():
                                for _ in range(9):
                                    torch.cuda.synchronize(); t0 = time.perf_counter()
                                    F.scaled_dot_product_attention(q, k, v, attn_mask = mask, is_causal = mk == "causal",
                                                                   enable_gqa = True)
                                    torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
                            row["ms"] = round(sorted(ts)[4], 3)
                        except Exception as e:
                            row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                        rows.append(row)


def task_vae(res, checkout, outdir):
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    backend = os.path.join(checkout, "studio", "backend")
    sys.path.insert(0, backend)
    import copy, logging, math, types
    import numpy as np
    import torch
    from diffusers import AutoencoderKLFlux2
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.profiler import ProfilerActivity, profile

    from core.inference import diffusion_speed as SP
    from core.inference import diffusion_vae_attn_chunked as C
    from core.training import diffusion_train_extras as X
    facts(res)
    res["module_file"] = C.__file__
    cfg = json.loads(Path(backend, "tests", "fixtures", "vae_tile_configs.json").read_text(encoding = "utf-8"))
    vae = AutoencoderKLFlux2.from_pretrained(VAE_REPO, subfolder = "vae", revision = cfg["families"]["flux.3-klein"]["revision"],
                                             token = False, torch_dtype = torch.float32).to("cuda").eval()
    im = Image.open(hf_hub_download(PHOTO[0], PHOTO[1], repo_type = "dataset", revision = PHOTO[2], token = False)).convert("RGB")
    W, H = 1152, 864
    s = max(W / im.width, H / im.height)
    im = im.resize((round(im.width * s + 0.5), round(im.height * s + 0.5)), Image.LANCZOS).crop((0, 0, W, H))
    x = torch.from_numpy(np.asarray(im, dtype = np.uint8).copy()).permute(2, 0, 1)[None].to("cuda", torch.float32) / 127.5 - 1
    to8 = lambda t: ((t[0].float().nan_to_num(0).clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()

    def psnr(a, b):
        mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
        return round(10 * math.log10(255.0**2 / mse), 2) if mse else 999.0

    with torch.no_grad():
        with sdpa_kernel([SDPBackend.MATH]):
            z = vae.encode(x).latent_dist.mode()
            ref = to8(vae.decode(z).sample)
        res["latent"] = list(z.shape)
        res["ref_vs_photo_psnr"] = psnr(ref, np.asarray(im))
        Image.fromarray(ref).save(outdir / "vae_reference.png")
        half = copy.deepcopy(vae).to(torch.bfloat16)
        zh = z.to(torch.bfloat16)

        def arm(name, fn, image = True):
            junk(torch)
            try:
                with profile(activities = [ProfilerActivity.CPU]) as prof:
                    out = fn()
            except Exception as e:  # some wheels raise in the wide kernels: that is a result too
                res[name] = {"raised": f"{type(e).__name__}: {str(e)[:120]}", "finite": False, "rel_err": "nonfinite"}
                return
            r = res[name] = {"ops": ops(prof), "finite": bool(torch.isfinite(out).all()), "sha": sha(out)}
            if image:
                r["psnr_vs_math"] = psnr(to8(out), ref)
                Image.fromarray(to8(out)).save(outdir / f"vae_{name}.png")
            else:
                r["rel_err"] = rel(torch, out, z.double())
            ts = []
            for _ in range(6):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                fn(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
            r["ms"] = [round(t, 1) for t in ts]
            r["ms_median"] = round(sorted(ts[1:])[2], 1)

        arm("stock_decode_bf16", lambda: half.decode(zh).sample)
        arm("stock_encode_fp32", lambda: vae.encode(x).latent_dist.mode(), image = False)
        res["patched"] = C.install(half, types.SimpleNamespace(backend = "rocm"), logging.getLogger("probe"))
        arm("studio_decode_bf16", lambda: half.decode(zh).sample)
        from core.training.diffusion_dit_trainer import _guard_vae_attention
        res["trainer_patched"] = _guard_vae_attention(vae)
        arm("trainer_encode_fp32", lambda: vae.encode(x).latent_dist.mode(), image = False)
        arm("studio_decode_fp32", lambda: vae.decode(z).sample)
    os.environ[SP.COMPILE_VAE_ENV] = "1"
    res["decode_compile_allowed"] = SP._vae_decode_compile_allowed(types.SimpleNamespace(vae = half), "max")
    res["latent_cache_salt"] = X._latent_cache_salt()


def child(a):
    res = {"task": a.child}
    try:
        if a.child == "vae":
            task_vae(res, a.checkout, Path(a.out).parent)
        else:
            task_kernels(res, a.checkout, a.child)
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        res["traceback"] = traceback.format_exc()[-3000:]
    dump(a.out, res)


def swapped_python(swap):
    if not swap:
        return sys.executable, None
    spec, index = swap.split("|")
    src = Path(sys.prefix)
    dest = Path(os.environ["RUNNER_TEMP"]) / "i25195_venv"
    py = str(dest / "bin" / "python")
    if not dest.exists():
        subprocess.run(["cp", "-al", str(src), str(dest)], check = True)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PIP_CONSTRAINT", "UV_CONSTRAINT", "VIRTUAL_ENV")}
        r = subprocess.run([py, "-m", "pip", "install", "-q", "--no-cache-dir", "--index-url", index, "--extra-index-url",
                            "https://pypi.org/simple", *spec.split()], env = env, capture_output = True, text = True, errors = "replace")
        if r.returncode:
            shutil.rmtree(dest, ignore_errors = True)
            return None, "install: " + r.stderr[-1500:]
    return py, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default = ""); ap.add_argument("--checkout", default = "")
    ap.add_argument("--out", required = True); ap.add_argument("--swap", default = "")
    ap.add_argument("--tasks", default = "vae,core,studio,g4"); ap.add_argument("--child", default = "")
    a = ap.parse_args()
    a.checkout = str(Path(a.checkout).resolve())
    if a.child:
        return child(a)
    res = {"state": a.state, "checkout": a.checkout, "tasks": {}}
    dump(a.out, res)
    py, why = swapped_python(a.swap)
    if py is None:
        res["error"] = why
        return dump(a.out, res)
    out = Path(a.out).resolve()
    env = dict(os.environ, PYTHONPATH = a.checkout, UNSLOTH_DISABLE_AUTO_UPDATES = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1",
               UNSLOTH_COMPILE_LOCATION = str(out.parent / f"cc_{a.state}"))
    env = {k: v for k, v in env.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    for task in a.tasks.split(","):
        d = out.parent / f"{a.state}_{task}"
        d.mkdir(exist_ok = True)
        o = d / "obs.json"
        t0 = time.time()
        if task.startswith("g4"):
            e = dict(env, TORCHDYNAMO_DISABLE = "1" if task == "g4" else "0")
            cmd = [py, str(Path(__file__).with_name("i25195_g4_probe.py")), "--state", a.state, "--checkout", a.checkout,
                   "--out", str(o), "--tasks", "fwd,train_sdpa,train_eager" if task == "g4" else "train_default"]
        else:
            e = env
            cmd = [py, __file__, "--state", a.state, "--checkout", a.checkout, "--out", str(o), "--child", task]
        with open(d / "log.txt", "wb") as fh:
            try:
                rc = subprocess.run(cmd, env = e, cwd = str(d), stdout = fh, stderr = subprocess.STDOUT, timeout = 2700).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        got = json.loads(o.read_text(encoding = "utf-8")) if o.is_file() else {}
        got.update(rc = rc, seconds = round(time.time() - t0))
        log = (d / "log.txt").read_text(encoding = "utf-8", errors = "replace")
        got["said"] = [l[:300] for l in log.splitlines() if "wider than" in l][:3]
        if not o.is_file() or got.get("error"):
            got["log_tail"] = log[-1500:]
        res["tasks"][task] = got
        dump(a.out, res)


if __name__ == "__main__":
    sys.exit(main())
