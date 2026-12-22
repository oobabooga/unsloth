import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _h3mem import arm, shas, table  # noqa: E402,F401

KIND = "floor"
TITLE = "MiniMax-H3 host-RAM floor when every component is on the GPU (gfx1151 Linux)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows"]


def gates(obs):
    b, h = arm(obs, "base", "plain"), arm(obs, "head", "plain")
    return [("plain renders on both", b.get("verdict") == h.get("verdict") == "ok", f"{b.get('verdict')} {h.get('verdict')}"),
            ("plain frames equal on both", bool(shas(b)) and shas(b) == shas(h), f"{shas(b)} {shas(h)}"),
            ("a pool too full for the set is refused at the load, never parked", _parked_refused(obs), str({k: arm(obs, "head", "cap31pool").get(k) for k in ("verdict", "load_error", "error", "rc")})[:500]),
            ("plain is whole-set resident", (b.get("state") or {}).get("offload_policy") == "none", str(b.get("state")))]


def _parked_refused(obs):
    r = arm(obs, "head", "cap31pool")
    return r.get("verdict") == "refused_at_load" and "free on this GPU" in str(r.get("load_error"))


def _bad(o):
    """Judged inside one state: every arm must render, with the frames of that state's own uncapped arm."""
    arms, why = o.get("arms") or {}, []
    want = shas(arms.get("plain") or {})[:1]
    for name in ("ballast16", "cap31"):
        r = arms.get(name) or {}
        if r.get("verdict") == "void":
            continue
        if r.get("verdict") != "ok" or shas(r)[:1] != want:
            why.append(f"{name}: {r.get('verdict')} {str(r.get('gate'))[:160]} {r.get('clips')}")
    return why


def base_shows_defect(base):
    why = _bad(base)
    return bool(why), "; ".join(why) or "every arm renders"


def head_is_fixed(head):
    why = _bad(head)
    return not why, "; ".join(why) or "every arm renders the uncapped frames"
