"""Decode buffer of the image VAEs on the processor, with and without direct convolution."""
TITLE = "VAE decode buffer on the processor"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []
def gates(obs):
    b = obs.get("base") or {}; return [("ran", bool(b.get("done")) and not b.get("error"), str(b.get("error"))[-400:]), ("a buffer was read in every cell", bool(b.get("cells")) and all(c.get("buffer") for c in b["cells"]), "")]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join(["```"] + [str(x)[:400] for x in (obs.get("base") or {}).get("cells", [])] + ["```"])
