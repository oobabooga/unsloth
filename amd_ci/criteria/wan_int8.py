"""Judges probes/wan_int8_probe.py."""
import json

TITLE = "A small Wan 2.2 Q4 GGUF on a real gfx1151: INT8 multiply, base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
WAN = ("wan2.2-ti2v-5b", "wan2.2-t2v-a14b")
WANT = dict(marked=20, calls=20, finite=True, off_bit_equal=True, env_off_marked=0,
            precision_off_marked=0, wide_marked=0, pair=40, mixed_pair=0)


def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        ok = not o.get("error") and "gfx1151" in str(o.get("arch")) and bool(o.get("patched"))
        out.append((f"{s}: gfx1151, GGUF forward patched, no error", ok, str(o.get("error") or o.get("arch"))[-600:]))
    return out


def base_shows_defect(o):
    return all(o[w]["marked"] == 0 and o[w]["calls"] == 0 for w in WAN), "base marks nothing on Wan 2.2"


def head_is_fixed(o):
    bad = []
    for w in WAN:
        r = o[w]
        bad += [f"{w} {k}={r.get(k)} want {v}" for k, v in WANT.items() if r.get(k) != v]
        if not r["now_vs_fp32"] < 1.25 * r["stored_vs_fp32"] + 0.01:
            bad.append(f"{w} error {r['now_vs_fp32']} vs stored {r['stored_vs_fp32']}")
    old = o["wan2.1-t2v-1.3b"]
    if old["marked"] or old["calls"] or old["now_vs_stored"]:
        bad.append(f"Wan 2.1 changed: {old}")
    if o["ltx_refusal"]:
        bad.append(f"LTX refused: {o['ltx_refusal']}")
    return not bad, "; ".join(bad) or "all as wanted"


def table(obs):
    return "\n\n".join(f"**{s}**\n```\n{json.dumps(o, indent=1)[:3500]}\n```" for s, o in obs.items())
