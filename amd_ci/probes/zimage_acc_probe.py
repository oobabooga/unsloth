#!/usr/bin/env python3
"""Compiled Z-Image INT8 block, one fresh process and compile cache per run: bytes and error against fp32, over seeds."""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--checkout", required=True)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--child", default="")
ap.add_argument("--dim", type=int, default=3840)
ap.add_argument("--dev", default="cuda:0")
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--reps", type=int, default=3)
a = ap.parse_args()
backend = str(Path(a.checkout).resolve() / "studio" / "backend")


def child(config):
    sys.path.insert(0, backend)
    import logging
    import types
    import torch
    import diffusers.models.transformers.transformer_z_image as zmod
    from core.inference import diffusion_native_quant as nq
    from core.inference import diffusion_native_w8a8_rdna as rdna
    from core.inference import diffusion_speed as speed
    from core.inference import diffusion_zimage_fused as zf
    from core.inference.diffusion_convrot import build_convrot_hadamard

    dev, bf = torch.device(a.dev), torch.bfloat16
    count = {"rotq": 0}
    launch = rdna._rotq_launch

    def counted(*x, **k):
        count["rotq"] += 1
        return launch(*x, **k)

    rdna._rotq_launch = counted
    cls = nq.native_linear_class()
    heads, seq = a.dim // 128, 4128 if a.dim == 3840 else 64

    class Ref(torch.nn.Module):
        def __init__(self, lin):
            super().__init__()
            self.lin = lin

        def forward(self, x):
            shape, x = x.shape, x.reshape(-1, x.shape[-1])
            h = build_convrot_hadamard(256, device=x.device, dtype=torch.float32)
            x = (x.float().reshape(x.shape[0], -1, 256) @ h).reshape(x.shape)
            s = x.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127.0
            q = (x / s).round().clamp(-127, 127)
            y = q @ self.lin.weight_q.float().t() * s * self.lin.weight_scale.view(torch.float32)
            y = y if self.lin.bias is None else y + self.lin.bias.float()
            return y.reshape(*shape[:-1], -1)

    def spots(blk):
        at, ff = blk.attention, blk.feed_forward
        return ((at, "to_q"), (at, "to_k"), (at, "to_v"), (at.to_out, "0"), (ff, "w1"), (ff, "w2"), (ff, "w3"))

    def model(seed):
        torch.manual_seed(seed)
        t = zmod.ZImageTransformer2DModel(dim=a.dim, n_layers=1, n_refiner_layers=1, n_heads=heads, n_kv_heads=heads,
                                          axes_dims=[32, 48, 48]).eval()
        return t.requires_grad_(False)

    def rel(x, y):
        return float((x.float() - y).norm() / y.norm())

    rows = []
    for seed in range(a.seeds):
        t = model(seed)
        blk = t.layers[0].to(dev, bf)
        flt = type(blk)(0, a.dim, heads, heads, 1e-5, True, modulation=True).eval()
        flt.load_state_dict(blk.state_dict())
        flt = flt.to(dev, torch.float32).requires_grad_(False)
        exact = type(blk)(0, a.dim, heads, heads, 1e-5, True, modulation=True).eval()
        exact.load_state_dict(blk.state_dict())
        exact = exact.to(dev, torch.float32).requires_grad_(False)
        for (p, n), (rp, rn) in zip(spots(blk), spots(exact)):
            q = cls(getattr(p, n), nq.NATIVE_INT8, act_int8=True, rot_group=256)
            setattr(p, n, q)
            setattr(rp, rn, Ref(q))
        g = torch.Generator().manual_seed(100 + seed)
        ang = torch.rand(1, seq, 64, generator=g) * 6.28
        args = (torch.randn(1, seq, a.dim, generator=g).to(dev, bf), torch.ones(1, seq, dtype=torch.bool, device=dev),
                torch.polar(torch.ones_like(ang), ang).to(torch.complex64).to(dev),
                torch.randn(1, 256, generator=g).to(dev, bf))
        f32 = tuple(v.float() if v.dtype == bf else v for v in args)
        zf.uninstall()
        with torch.no_grad():
            r_float, r_int8, eager = flt(*f32), exact(*f32), blk(*args)
        del flt, exact
        if config == "studio":
            assert speed._compile_repeated_blocks(types.SimpleNamespace(transformer=t), logging.getLogger("p"))
            run = blk
        else:
            zf.install(type("ZImageTransformer2DModel", (torch.nn.Module,), {})())
            run = torch.compile(blk)
        with torch.no_grad():
            for _ in range(2):
                count["rotq"] = 0
                out = run(*args)
        sha = hashlib.sha256(out.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:12]
        rows.append({"seed": seed, "sha": sha, "rotq": count["rotq"], "rdna": bool(blk.attention.to_q._rdna),
                     "int8_fp32": rel(out, r_int8), "float_fp32": rel(out, r_float), "vs_eager": rel(out, eager.float()),
                     "eager_int8_fp32": rel(eager, r_int8), "eager_float_fp32": rel(eager, r_float)})
        print(config, rows[-1], file=sys.stderr, flush=True)
    import torch._inductor.config as ic
    return {"rows": rows, "torch": torch.__version__, "hip": torch.version.hip, "zf": zf.__file__,
            "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") if torch.cuda.is_available() else "cpu",
            "emulate": ic.emulate_precision_casts, "scale_rblock": getattr(ic, "dynamic_scale_rblock", None)}


if a.child:
    try:
        o = child(a.child)
    except Exception:
        o = {"error": traceback.format_exc()[-3000:]}
        print(o["error"], file=sys.stderr)
    a.out.write_text(json.dumps(o), encoding="utf-8")
    sys.exit(0)

obs = {"state": a.state, "runs": {}}
a.out.parent.mkdir(parents=True, exist_ok=True)
for rep in range(a.reps if a.state in ("base", "head") else 1):
    for config in ("studio", "raw"):
        tmp = Path(tempfile.mkdtemp(prefix="zacc_"))
        out = tmp / "o.json"
        env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=str(tmp / "ind"))
        cmd = [sys.executable, __file__, "--state", a.state, "--checkout", a.checkout, "--out", str(out), "--child", config,
               "--dim", str(a.dim), "--dev", a.dev, "--seeds", str(a.seeds)]
        rc = subprocess.run(cmd, env=env, stdout=sys.stderr).returncode
        obs["runs"][f"{config}/{rep}"] = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"error": f"rc {rc}"}
        shutil.rmtree(tmp, ignore_errors=True)
        a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
