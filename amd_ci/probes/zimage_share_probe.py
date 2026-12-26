#!/usr/bin/env python3
"""Z-Image block with native INT8 on the real RDNA kernels: output hash and rotations per case and mode."""
import argparse, hashlib, json, sys, traceback
from pathlib import Path


def observe(backend):
    sys.path.insert(0, backend)
    import torch
    import diffusers
    import diffusers.models.transformers.transformer_z_image as zmod
    from peft import LoraConfig, inject_adapter_in_model
    from core.inference import diffusion_lora_addmm as addmm
    from core.inference import diffusion_native_quant as nq
    from core.inference import diffusion_native_w8a8_rdna as rdna
    from core.inference import diffusion_rdna_lora as rl
    from core.inference import diffusion_zimage_fused as zf
    from core.inference.diffusion_lora_files import _native_layers_as_linears

    dev, bf = torch.device("cuda", 0), torch.bfloat16
    obs = {"torch": torch.__version__, "hip": torch.version.hip, "gpu_available": torch.cuda.is_available(),
           "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""), "diffusers": diffusers.__version__,
           "zf_file": zf.__file__, "cases": {}}
    count = {"rotq": 0}
    launch = rdna._rotq_launch

    def counted(*a, **k):
        count["rotq"] += 1
        return launch(*a, **k)

    rdna._rotq_launch = counted
    cls = nq.native_linear_class()
    names = ["to_q", "to_k", "to_v", "w1", "w2", "w3"]

    def block(case):
        torch.manual_seed(0)
        blk = zmod.ZImageTransformerBlock(0, 3840, 30, 30, 1e-5, True, modulation=True).eval().to(dev, bf)
        a, f = blk.attention, blk.feed_forward
        for p, n in ((a, "to_q"), (a, "to_k"), (a, "to_v"), (a.to_out, "0"), (f, "w1"), (f, "w2"), (f, "w3")):
            setattr(p, n, cls(getattr(p, n), nq.NATIVE_INT8, act_int8=True, rot_group=256))
        if case.startswith("lora"):
            targets = names if case != "lora_some" else ["to_q", "to_v", "w3"]
            for adapter, rank in (("a", 16), ("b", 5)) if case == "lora_two" else (("a", 16),):
                cfg = LoraConfig(r=rank, lora_alpha=rank, target_modules=targets, init_lora_weights=False)
                with _native_layers_as_linears(blk):
                    inject_adapter_in_model(cfg, blk, adapter_name=adapter)
            for m in blk.modules():
                if isinstance(m.__dict__.get("scaling"), dict):
                    m.set_adapter(list(m.lora_A))
                    for ad in m.lora_A:
                        m.lora_A[ad].to(dev, bf)
                        m.lora_B[ad].to(dev, bf)
                        m.scaling[ad] = torch.tensor(0.8, device=dev)
        if case == "streamed":
            a.to_v.register_forward_pre_hook(lambda m, i: None)
            f.w3.register_forward_pre_hook(lambda m, i: None)
        return blk.requires_grad_(False)

    g = torch.Generator().manual_seed(1)
    seq = 4128
    ang = torch.rand(1, seq, 64, generator=g) * 6.28
    args = (torch.randn(1, seq, 3840, generator=g).to(dev, bf), torch.ones(1, seq, dtype=torch.bool, device=dev),
            torch.polar(torch.ones_like(ang), ang).to(torch.complex64).to(dev), torch.randn(1, 256, generator=g).to(dev, bf))
    for kernel_lora in (True, False):
        for case in ("plain", "streamed", "lora", "lora_some", "lora_two"):
            if case.startswith("lora"):
                assert addmm.install()
                rl._STATE["on"].clear()
                if kernel_lora:
                    rl.prepare_cards()
                else:
                    rl._STATE["on"][0] = False
            elif not kernel_lora:
                continue
            for mode in ("eager", "compiled"):
                key = f"{case}/{'kernel' if kernel_lora else 'addmm'}/{mode}"
                try:
                    blk = block(case)
                    zf.uninstall()
                    with torch.no_grad():
                        stock = blk(*args)
                        again = blk(*args)
                    zf.install(type("ZImageTransformer2DModel", (torch.nn.Module,), {})())
                    run = torch.compile(blk) if mode == "compiled" else blk
                    with torch.no_grad():
                        for _ in range(2):
                            count["rotq"] = 0
                            out = run(*args)
                    raw = out.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                    obs["cases"][key] = {"sha": hashlib.sha256(raw).hexdigest()[:16], "rotq": count["rotq"],
                                         "stock_repeats": torch.equal(stock, again),
                                         "equal_stock_eager": torch.equal(out, stock),
                                         "rel_stock_eager": float((out.float() - stock.float()).norm() / stock.float().norm()),
                                         "finite": bool(torch.isfinite(out).all()), "std": float(out.float().std()),
                                         "rdna": bool(blk.attention.to_k.__dict__.get("_rdna") or
                                                      getattr(blk.attention.to_k, "base_layer", blk.attention.to_k)._rdna),
                                         "lora_kernel": rl._STATE["on"].get(0), "lora_why": rl._STATE["why"].get(0)}
                except Exception:
                    obs["cases"][key] = {"error": traceback.format_exc()[-1500:]}
                torch._dynamo.reset()
                print(key, obs["cases"][key], file=sys.stderr, flush=True)
    obs["broken"] = str(rdna._STATE.get("broken"))
    return obs


ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--checkout", required=True)
ap.add_argument("--out", required=True, type=Path)
a = ap.parse_args()
try:
    o = observe(str(Path(a.checkout).resolve() / "studio" / "backend"))
except Exception:
    o = {"fatal": traceback.format_exc()[-3000:], "cases": {}}
o["state"] = a.state
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(o, indent=1, default=str), encoding="utf-8")
print(json.dumps(o, indent=1, default=str), file=sys.stderr)
