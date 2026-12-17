#!/usr/bin/env python3
"""Probe: MiniMax-H3-Image tiny pipeline loaded on the real ROCm GPU from private safetensors mappings of the TE,
DiT and VAE. Per placement (fresh child): smaps Anonymous kB inside private mappings of those files (copy-on-write
pages the H2D copies turned anonymous), shared mappings of them, and two 2-step 64x64 renders."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

CASES = ("resident", "dit_resident")


def _smaps(paths: set) -> dict:
    out = {"private_anon_kb": 0, "private_rss_kb": 0, "shared_rss_kb": 0, "private_maps": 0, "shared_maps": 0}
    cur = None
    with open("/proc/self/smaps", encoding = "utf-8", errors = "replace") as fh:
        for line in fh:
            head = line.split(None, 5)
            if head and "-" in head[0] and not head[0].endswith(":"):
                cur = None
                if len(head) >= 6 and head[5].rstrip("\n") in paths:
                    cur = "shared" if head[1].endswith("s") else "private"
                    out[cur + "_maps"] += 1
            elif cur == "private" and head and head[0] == "Anonymous:":
                out["private_anon_kb"] += int(head[1])
            elif cur and head and head[0] == "Rss:":
                out[cur + "_rss_kb"] += int(head[1])
    return out


def child(case: str, checkout: Path, out: Path) -> None:
    backend = checkout / "studio" / "backend"
    sys.path[:0] = [str(backend), str(backend / "tests")]
    os.environ["UNSLOTH_H3_IMAGE_SOURCE_RESIZE"] = "0"
    import tempfile

    import torch
    from safetensors.torch import load_file, save_file

    import _minimax_h3_image_tiny as tiny
    from core.inference import diffusion_minimax_h3_image as h3i
    from core.inference.rocm_shared_mapping import shared_mapping_wanted

    res = {
        "case": case,
        "torch_hip": torch.version.hip,
        "cuda_available": torch.cuda.is_available(),
        "shared_mapping_wanted": bool(shared_mapping_wanted()),
        "has_switch": hasattr(h3i, "H3_IMAGE_SHARED_UPLOAD_ENV"),
        "h3i_file": h3i.__file__,
    }
    tmp = Path(tempfile.mkdtemp(prefix = "h3i_probe_"))
    files: set = set()

    def mapped(module, name):
        path = tmp / name
        state = {k: v.detach().contiguous() for k, v in module.state_dict().items()}
        save_file(state, str(path))
        module.load_state_dict(load_file(str(path)), strict = False, assign = True)
        files.add(str(path))
        return module

    pad_mib = 1024
    ctl = tmp / "control.safetensors"
    save_file({"w": torch.randn(pad_mib * 2**19, dtype = torch.float32).to(torch.bfloat16)}, str(ctl))
    host = load_file(str(ctl))["w"]
    files.add(str(ctl))
    dev_copy = host.to("cuda")
    torch.cuda.synchronize()
    res["control"] = _smaps({str(ctl)})
    del dev_copy, host
    files.discard(str(ctl))

    root = tmp / "release"
    refs = tiny.make_tiny_release(root)
    te = tiny.make_text_encoder(refs["tokenizer"], layers = 51, seed = 3)
    # 1 GiB on a TE layer the dit_resident plan streams (>= te_resident_layers); the kept reference holds the
    # original host view so its mapping can be read after the upload / stream copies.
    pad_owner = te.model.language_model.layers[40]
    pad_owner.register_buffer("_probe_pad", torch.randn(pad_mib * 2**19, dtype = torch.float32).to(torch.bfloat16))
    te = mapped(te, "te.safetensors")
    kept = pad_owner._probe_pad
    dit, _ = h3i.load_h3_image_transformer(
        root, dtype = torch.bfloat16, scheme = None, device = "cpu", keep_on_device = False
    )
    dit = mapped(dit, "dit.safetensors")
    orig_vae = h3i.load_h3_image_vae
    h3i.load_h3_image_vae = lambda r, **kw: mapped(orig_vae(r, **kw), "vae.safetensors")
    real_plan = h3i.plan_placement

    def forced(**kw):
        kw["vram_gb"], kw["host_gb"] = 48.0, 58.0
        kw["forced"] = h3i.PLACE_RESIDENT if case == "resident" else h3i.PLACE_DIT_RESIDENT
        plan = real_plan(**kw)
        if case == "dit_resident":
            plan.te_resident_layers = 20
        return plan

    h3i.plan_placement = forced
    res["before_load"] = _smaps(files)
    pipe = h3i.load_minimax_h3_image_pipeline(
        str(root),
        device = "cuda",
        dtype = torch.bfloat16,
        transformer_quant = "bf16",
        text_encoder = te,
        transformer = dit,
        local_files_only = True,
    )
    res["placement"] = pipe._unsloth_h3_plan.placement
    res["after_load"] = _smaps(files)
    imgs = []
    for prompt, seed in (("a cat", 11), ("the cat", 12)):
        img = pipe(
            prompt = prompt,
            width = 64,
            height = 64,
            num_inference_steps = 2,
            generator = torch.Generator().manual_seed(seed),
            output_type = "pt",
        ).images
        imgs.append(img.float().cpu().flatten().tolist())
    torch.cuda.synchronize()
    res["after_render"] = _smaps(files)
    res["pad_device"] = str(pad_owner._probe_pad.device)
    res["kept_numel"] = int(kept.numel())
    res["images"] = imgs
    pipe.release()
    out.write_text(json.dumps(res), encoding = "utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state")
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--subdir", default = "studio/backend")
    ap.add_argument("--child")
    args = ap.parse_args()
    if args.child:
        child(args.child, args.checkout.resolve(), args.out)
        return 0
    obs = {"state": args.state, "cases": {}}
    for case in CASES:
        part = args.out.with_suffix(f".{case}.json")
        p = subprocess.run(
            [sys.executable, __file__, "--child", case, "--checkout", str(args.checkout), "--out", str(part)],
            capture_output = True,
            text = True,
            timeout = 1800,
        )
        entry = {"rc": p.returncode, "tail": (p.stdout + p.stderr)[-3000:]}
        if p.returncode == 0 and part.is_file():
            entry.update(json.loads(part.read_text(encoding = "utf-8")))
        obs["cases"][case] = entry
    args.out.write_text(json.dumps(obs), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
