"""arms_n.py TREE m|q [all]: the one change of an arm. m = main, but Z-Image without its entry (the control: this model is known to draw lots on RTX 40). q = every family without an entry gets it (Z-Image as on main); all: also the families whose entry does not name this card."""
import re, sys
from pathlib import Path
T, arm = Path(sys.argv[1]) / "studio/backend/core/inference", sys.argv[2]; f = T / "diffusion_families.py"; t = f.read_text()
if arm == "m":
    a = '        filter_reduction_configs_archs = _REDUCTION_RACE_ARCHS + ((10, 0), "gfx1151"'; assert t.count(a) == 1, "entry of Z-Image not found"; t = re.sub(re.escape(a) + r'[^\n]*\n', "", t); f.write_text(t); print("ARM m: Z-Image without its entry")
elif arm == "n":      # the decoder of a U-Net model stays uncompiled
    s = T / "diffusion_speed.py"; t = s.read_text(); a = "    if _denoiser_unet(pipe) is not None:\n        return True\n    # H3's fused decoder"; assert t.count(a) == 1; s.write_text(t.replace(a, a.replace("return True", 'return compile_config._rocm_gfx_arch() != "gfx1151"'))); print("ARM n: the line of the repair")
else:
    n = []
    for g in (f, T / "video_families.py"):
        t = g.read_text(); out = []
        for i, b in enumerate(re.split(r"(?m)^(?=    (?:Diffusion|Video)Family\()", t)):
            h = b.split("\n    ),\n")[0]
            if i and ("filter_reduction_configs" not in h or (sys.argv[3:] == ["all"] and "filter_reduction_configs = True" not in h and 'name = "z-image"' not in h)): b = re.sub(r"(?m)^(        name = ([^\n]+),\n)", r"\1        filter_reduction_configs = True,\n", b, count=1); n.append(re.search(r"(?m)^        name = (.+),$", b).group(1))
            out.append(b)
        g.write_text("".join(out))
    s = T / "diffusion_speed.py"; t = s.read_text()      # the compiled decode of a U-Net model gets the same fixed size
    for a, b, c in (("            eager_when_tiled = _vae_eager_when_tiled(pipe),\n", "            eager_when_tiled = _vae_eager_when_tiled(pipe),\n            filter_reductions = filter_reductions,\n", 1), ("    max_autotune: bool = False,\n    eager_when_tiled: bool = False,\n) -> bool:", "    max_autotune: bool = False,\n    eager_when_tiled: bool = False,\n    filter_reductions: bool = False,\n) -> bool:", 1), ("        compiled = torch.compile(decode, **kwargs)\n", "        if filter_reductions:\n            pin_reduction_configs(kwargs, logger)\n        compiled = torch.compile(decode, **kwargs)\n", 1)):
        assert t.count(a) == c, a; t = t.replace(a, b)
    s.write_text(t); assert len(n) >= 12, n; print("ARM q: entry added for", *n)
