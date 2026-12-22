import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _h3mem import arm, shas, table  # noqa: E402,F401

KIND = "file"
TITLE = "MiniMax-H3 with 64 GB of the pool free: text encoder read from its file (gfx1151 Linux)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows"]


def gates(obs):
    b, h = arm(obs, "base", "plain"), arm(obs, "head", "plain")
    return [("plain renders on both", b.get("verdict") == h.get("verdict") == "ok", f"{b.get('verdict')} {h.get('verdict')}"),
            ("plain frames equal on both", bool(shas(b)) and shas(b) == shas(h), f"{shas(b)} {shas(h)}"),
            ("plain keeps the encoder resident", (h.get("state") or {}).get("te_from_file") == "False", str(h.get("state")))]


def _bad(o):
    arms = o.get("arms") or {}
    r, p = arms.get("pool64") or {}, arms.get("plain") or {}
    return r.get("verdict") != "ok" or shas(r) != shas(p), f"pool64 {r.get('verdict')} {r.get('clips')} vs plain {p.get('clips')} {str(r.get('load_error'))[:200]}"


def base_shows_defect(base):
    return _bad(base)


def head_is_fixed(head):
    bad, why = _bad(head)
    return not bad, why
