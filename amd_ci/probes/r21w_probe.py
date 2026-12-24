#!/usr/bin/env python3
"""Memory of the image decoder at 1024 px on Radeon: main against the change, PyTorch held to 8 GB and less, with the shipped MIOpen records and without them. Real VAE weights, one fixed latent."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out"); p.add_argument("--one"); a, _ = p.parse_known_args()
VAES = {"flux3": ("unsloth/flux-3-image-klein-FP8", "AutoencoderKLFlux2"), "zimage": ("Tongyi-MAI/Z-Image-Turbo", "AutoencoderKL")}


def one(c):
    import torch, diffusers, hashlib, logging, re
    sys.path.insert(0, os.getcwd())
    from core.inference import diffusion_vae_oom as oom, diffusion_vae_tiling as vt
    try:
        from core.inference import diffusion_vae_attn_chunked as ch; chunk = getattr(ch, "install", None)
    except Exception: chunk = None
    repo, cls = VAES[c["vae"]]; r = dict(c); log = []
    class L:
        def __getattr__(s, n): return lambda m, *x, **k: log.append((n + " " + (m % x if x else m))[:260])
    vae = getattr(diffusers, cls).from_pretrained(repo, subfolder = "vae", torch_dtype = torch.bfloat16, token = False).to("cuda").eval()
    if c.get("cl"): vae.to(memory_format = torch.channels_last)
    if chunk:
        try: r["chunked"] = str(chunk(vae, L()))
        except Exception as e: r["chunked"] = repr(e)[:120]
    vt.install(vae, L()); oom.install(vae, L()); vae.use_tiling = bool(c.get("tiling", True))
    total = torch.cuda.get_device_properties(0).total_memory
    if c.get("gb"): torch.cuda.set_per_process_memory_fraction(c["gb"] * 2**30 / total, 0); mg = torch.cuda.mem_get_info; T = int((c["gb"] + 0.5) * 2**30); f = lambda *x, **k: (max(0, min(mg(*x, **k)[0], T - 2**29 - torch.cuda.memory_reserved())), T); torch.cuda.mem_get_info = torch.cuda.memory.mem_get_info = f
    n = vae.config.latent_channels; w, h = c["size"]; k = 8
    z = (torch.randn(1, n, h // k, w // k, generator = torch.Generator().manual_seed(0)) + torch.linspace(-1, 1, h // k).view(1, 1, -1, 1)).to("cuda", torch.bfloat16)
    r["t"], r["peak"], r["err"] = [], [], None
    for i in range(c.get("n", 4)):
        torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated(); torch.cuda.synchronize(); t = time.perf_counter()
        try:
            with torch.no_grad(): out = vae.decode(z, return_dict = False)[0]
            torch.cuda.synchronize(); r["t"].append(round(time.perf_counter() - t, 3)); r["sha"] = hashlib.sha256(out.float().cpu().numpy().tobytes()).hexdigest()[:12]
            if i == 0: torch.save(out.float().cpu(), c["save"])
        except Exception as e: r["err"] = str(e)[:260]; break
        finally: r["peak"].append((torch.cuda.max_memory_allocated() - base) >> 20)
    r["by"] = vae.__dict__.get("_unsloth_vae_oom_stats", {}).get("recovered_by"); r["log"] = log[-8:]; print("ONE " + json.dumps(r), flush = True)


if a.one: one(json.loads(a.one)); raise SystemExit
out = Path(a.out).resolve(); R = {"state": a.state, "rows": []}; tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r21w"; tmp.mkdir(parents = True, exist_ok = True)
if a.state == "head":
    head = Path(os.path.abspath(a.checkout)) / "studio/backend"; T = {"fix": head, "main": head.parents[1].parent / "base/studio/backend"}
    R["trees"] = {k: "_strip_decode" in (d / "core/inference/diffusion_vae_oom.py").read_text() for k, d in T.items()}
    def go(tree, vae, size, gb, db, **kw):
        c = dict(tree = tree, vae = vae, size = size, gb = gb, db = db, save = str(tmp / f"{tree}_{vae}_{size[0]}x{size[1]}_{gb}_{db}.pt"), **kw)
        e = {k: v for k, v in os.environ.items() if "TOKEN" not in k}; e.update(HF_HOME = str(tmp / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(tmp / "home"), PYTHONPATH = str(T[tree]), PYTHONUTF8 = "1")
        e["MIOPEN_USER_DB_PATH"] = str(tmp / ("db_" + db)); os.makedirs(e["MIOPEN_USER_DB_PATH"], exist_ok = True)
        if db == "im2col": e["MIOPEN_DEBUG_FIND_ONLY_SOLVER"] = "GemmFwdRest;GemmFwd1x1_0_1;GemmFwd1x1_0_2"  # the solver whose work area is 9 copies of the input
        x = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", json.dumps(c)], cwd = T[tree], env = e, capture_output = True, text = True, encoding = "utf-8", errors = "replace")
        l = [q for q in x.stdout.splitlines() if q.startswith("ONE ")]; r = json.loads(l[0][4:]) if l else {**c, "err": "no result " + (x.stderr or "")[-600:]}
        if tree == "fix" or gb:
            try:
                import torch; ref = torch.load(tmp / f"main_{vae}_{size[0]}x{size[1]}_0_{db}.pt"); got = torch.load(c["save"]); m = float(((ref - got) ** 2).mean()); r["psnr"] = 99.0 if m == 0 else round(10 * __import__("math").log10(4 / m), 1); r["max"] = round(float((ref - got).abs().max()), 4)
            except Exception: pass
        r.pop("save", None); R["rows"].append(r); out.write_text(json.dumps(R, indent = 1)); print(json.dumps(r)[:700], flush = True)
    for vae in VAES:
        for db in ("im2col", "shipped"):
            for size, limits in (((1024, 1024), (7.5, 6, 5, 4)), ((832, 1216), (5,)), ((768, 768), (3,))):
                for tree in ("main", "fix"): go(tree, vae, size, 0, db)
                for gb in limits:
                    for tree in ("main", "fix"): go(tree, vae, size, gb, db)
else: out.write_text(json.dumps(R))
