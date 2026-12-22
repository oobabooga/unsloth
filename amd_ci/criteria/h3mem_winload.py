import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _h3mem import arm, shas, table  # noqa: E402,F401

KIND = "winload"
TITLE = "MiniMax-H3 host RAM during the load (gfx1151 Windows)"
MODE = "regression"
NEEDS = ["gpu", "rocm"]


def gates(obs):
    return [("plain renders on both", all(arm(obs, s, "plain").get("verdict") == "ok" for s in ("base", "head")), str([arm(obs, s, "plain").get("verdict") for s in ("base", "head")]))]


def head_is_worse(base, head):
    b, h = arm({"base": base}, "base", "plain"), arm({"head": head}, "head", "plain")
    p = (h.get("peaks") or {}).get("load") or {}
    over = p.get("private_less_torch_max", 1e9) > 17.0
    return over or shas(b) != shas(h), f"host peak at load {p} GB against the 17 GB floor; frames {shas(b)} {shas(h)}"
