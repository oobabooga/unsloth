"""fill.py TREE MODELS [NAME...]: draws random weights for every part of a model folder that has only its config.json (bf16 files, seed 0), on the card when there is one. Done parts are skipped."""
import json, os, sys, time
from pathlib import Path
def cls_of(name, tree):
    import diffusers, transformers
    for m in (diffusers, transformers):
        if getattr(m, name, None) is not None: return getattr(m, name)
    sys.path.insert(0, tree + "/studio/backend"); from core.inference import diffusion_moss_image as moss; return moss.in_tree_class(name)
def part(d, tree, dev):
    import torch
    cfg = json.loads((d / "config.json").read_text()); name = cfg.get("_class_name") or (cfg.get("architectures") or [None])[0]; cls = cls_of(name, tree); torch.manual_seed(0); g = torch.Generator(dev).manual_seed(1)
    with torch.device(dev): m = cls._from_config(cls.config_class.from_dict(cfg), torch_dtype=torch.float32) if "_class_name" not in cfg else cls.from_config({k: v for k, v in cfg.items() if not k.startswith("_")})
    m = m.to(dev); n = 0
    with torch.no_grad():
        for p in m.parameters():      # a layer that starts at zero would hide every difference
            if p.ndim >= 2 and p.numel() and not torch.any(p != 0): p.copy_(torch.randn(p.shape, generator=g, device=p.device, dtype=torch.float32).mul_(0.02).to(p.dtype)); n += 1
    m.to(torch.bfloat16).cpu().save_pretrained(str(d), safe_serialization=True); return name, sum(p.numel() for p in m.parameters()), n
def main():
    import torch
    tree, root = sys.argv[1], Path(sys.argv[2]); dev = "cuda" if torch.cuda.is_available() else "cpu"
    for d in sorted(p for p in root.iterdir() if p.is_dir() and (not sys.argv[3:] or p.name in sys.argv[3:])):
        (d / "LEFT_OUT").unlink(missing_ok=True)
        try: fill(d, tree, dev)
        except Exception as x: (d / "LEFT_OUT").write_text(repr(x)[:800]); print("LEFT OUT", d.name, repr(x)[:300].replace("\n", " "), flush=True)      # one model that this PC's packages cannot build never ends the job
def fill(d, tree, dev):
    for c in sorted(x.parent for x in d.glob("*/config.json")):
        if any(c.glob("*.safetensors")): continue
        j = json.loads((c / "config.json").read_text())
        if not (j.get("architectures") or str(j.get("_class_name", "")).startswith(("Auto", "MOSS")) or any(x in str(j.get("_class_name", "")) for x in ("Transformer", "UNet"))): continue
        t = time.time(); r = part(c, tree, dev); print("FILLED", d.name, c.name, *r, f"{time.time() - t:.1f} s", flush=True)
if __name__ == "__main__": main()
