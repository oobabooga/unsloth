#!/usr/bin/env python3
"""Probe: a 4-image VAE decode on the real card, real diffusers classes and sizes, random weights."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

KL = dict(
    block_out_channels=(128, 256, 512, 512),
    down_block_types=("DownEncoderBlock2D",) * 4,
    up_block_types=("UpDecoderBlock2D",) * 4,
    layers_per_block=2,
    norm_num_groups=32,
)


def build(torch, diffusers, name):
    torch.manual_seed(0)
    cls = getattr(diffusers, name)
    if name == "AutoencoderKL":
        vae, chans = cls(latent_channels=16, sample_size=1024, use_quant_conv=False, use_post_quant_conv=False, **KL), 16
    elif name == "AutoencoderKLFlux2":
        vae, chans = cls(), 32
    else:
        vae, chans = cls(), 16
    return vae.to("cuda", torch.bfloat16).eval(), chans


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a, _ = ap.parse_known_args()
    sys.path.insert(0, str(a.checkout / "studio" / "backend"))
    out: dict = {"cells": {}}
    import diffusers
    import torch

    from core.inference import diffusion_vae_oom as O
    from core.inference import diffusion_vae_attn_chunked as C
    from core.inference import diffusion_vae_rows as R

    out["module"] = str(Path(R.__file__).resolve())
    out["torch"], out["hip"] = torch.__version__, torch.version.hip
    p = torch.cuda.get_device_properties(0)
    out["arch"], out["integrated"] = getattr(p, "gcnArchName", None), int(getattr(p, "is_integrated", -1))
    for name in ("AutoencoderKL", "AutoencoderKLFlux2", "AutoencoderKLQwenImage"):
        vae, chans = build(torch, diffusers, name)
        # As Studio does: AMD's fused SDPA kernels compute the VAE's 512-wide head wrong on this card.
        out.setdefault("attn_patched", {})[name] = C.install(vae) or C.patch_attention_modules(vae)
        calls: list = []
        oom_at: list = []
        orig = vae._decode

        def spy(z, *args, _orig=orig, **kw):
            calls.append(int(z.shape[0]))
            if oom_at and len(calls) == oom_at[0]:
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return _orig(z, *args, **kw)

        vae._decode = spy
        O.install(vae)

        def run(z):
            calls.clear()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            with torch.inference_mode():
                img = vae.decode(z, return_dict=False)[0]
            torch.cuda.synchronize()
            dt = time.perf_counter() - t
            return img.float().cpu(), dt, torch.cuda.max_memory_allocated() / 2**20, list(calls)

        for side in (512, 1024):
            lat = side // 8
            shape = (4, chans, 1, lat, lat) if "Qwen" in name else (4, chans, lat, lat)
            z = torch.randn(shape, generator=torch.Generator().manual_seed(1)).to("cuda", torch.bfloat16)
            cell: dict = {}
            out["cells"][f"{name}@{side}"] = cell
            try:
                run(z)
                run(z[:1])
                solo = [run(z[i : i + 1]) for i in range(4)]
                again = torch.cat([run(z[i : i + 1])[0] for i in range(4)])
                runs = [run(z) for _ in range(3)]
                img, _, peak, seen = runs[-1]
                ref = torch.cat([s[0] for s in solo])
                diff = lambda a, b: float((a.clamp(-1, 1) - b.clamp(-1, 1)).abs().max() * 127.5)  # noqa: E731
                cell.update(finite=bool(torch.isfinite(img).all()), aa_diff_255=diff(again, ref), calls=seen, peak_mib=peak, solo_peak_mib=max(s[2] for s in solo),
                            seconds=statistics.median(r[1] for r in runs), spread=[r[1] for r in runs],
                            solo_seconds=sum(s[1] for s in solo), equal_solo=bool(torch.equal(img, ref)),
                            max_diff_255=diff(img, ref))
                if side == 512:
                    oom_at[:] = [3] if seen != [4] else [1]
                    rec, _, _, seen = run(z)
                    oom_at.clear()
                    cell.update(oom_calls=seen, oom_equal_solo=bool(torch.equal(rec, ref)), oom_diff_255=diff(rec, ref), oom_tiling_left=bool(vae.use_tiling))
                    n = 2000
                    t = time.perf_counter()
                    for _ in range(n):
                        R.row_chunk(vae, z)
                    cell["row_chunk_us"] = (time.perf_counter() - t) / n * 1e6
            except Exception as exc:  # noqa: BLE001
                cell["error"] = f"{type(exc).__name__}: {exc}"[:400]
        if name == "AutoencoderKLFlux2":
            try:
                frames: list = []

                def backend(gm, inputs):
                    frames.append(1)
                    return gm.forward

                vae.decoder.forward = torch.compile(vae.decoder.forward, backend=backend)
                z = torch.randn(4, chans, 64, 64, device="cuda", dtype=torch.bfloat16)
                run(z[:1])
                first = len(frames)
                run(z)
                out["compiles"] = {"after_one_image": first, "after_batch": len(frames)}
            except Exception as exc:  # noqa: BLE001
                out["compiles"] = {"error": f"{type(exc).__name__}: {exc}"[:400]}
        del vae, orig, spy, run
        torch.cuda.empty_cache()
    a.out.write_text(json.dumps(out), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
