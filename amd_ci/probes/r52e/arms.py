"""arms.py TREE m|q [all]: the one change of an arm. m = main, but Z-Image without its entry (the control: this model is known to draw lots on RTX 40). q = every family without an entry gets it (Z-Image as on main); all: also the families whose entry does not name this card."""
import re, sys
from pathlib import Path
T, arm = Path(sys.argv[1]) / "studio/backend/core/inference", sys.argv[2]; f = T / "diffusion_families.py"; t = f.read_text()
if arm == "m":
    a = '        filter_reduction_configs_archs = _REDUCTION_RACE_ARCHS + ((10, 0), "gfx1151"'; assert t.count(a) == 1, "entry of Z-Image not found"; t = re.sub(re.escape(a) + r'[^\n]*\n', "", t); f.write_text(t); print("ARM m: Z-Image without its entry")
else:
    n = []
    for g in (f, T / "video_families.py"):
        t = g.read_text(); out = []
        for i, b in enumerate(re.split(r"(?m)^(?=    (?:Diffusion|Video)Family\()", t)):
            h = b.split("\n    ),\n")[0]
            if i and ("filter_reduction_configs" not in h or (sys.argv[3:] == ["all"] and "filter_reduction_configs = True" not in h and 'name = "z-image"' not in h)): b = re.sub(r"(?m)^(        name = ([^\n]+),\n)", r"\1        filter_reduction_configs = True,\n", b, count=1); n.append(re.search(r"(?m)^        name = (.+),$", b).group(1))
            out.append(b)
        g.write_text("".join(out))
    assert len(n) >= 12, n; print("ARM q: entry added for", *n)
