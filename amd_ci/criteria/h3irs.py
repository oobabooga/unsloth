"""Streamed MiniMax-H3-Image on the RDNA int8 kernels, 17 GB budget on gfx1151."""
import json

KIND = "h3irs"
TITLE = "MiniMax-H3-Image int8 under a 17 GB budget (gfx1151)"
MODE = "differential"
NEEDS = ["gpu", "rocm"]


def arm(o, n):
    return ((o or {}).get("arms") or {}).get(n) or {}


def layout(r):
    return (r.get("report") or {}).get("layout")


def shas(r, tag = ""):
    return {i["i"]: i["sha"] for i in r.get("images") or [] if i.get("tag", "") == tag}


def gates(obs):
    h = obs.get("head") or {}
    return [("the resident reference rendered on head", arm(h, "free").get("verdict") == "ok", str(arm(h, "free").get("verdict")))]


def base_shows_defect(base):
    b = arm(base, "auto17"), arm(base, "int817")
    return any(layout(r) != "hosted_native_w8a8_rdna" for r in b), str([(r.get("verdict"), layout(r), str(r.get("load_error"))[:200]) for r in b])


def state_is_fixed(name, o):
    ok = [arm(o, n).get("verdict") == "ok" and layout(arm(o, n)) == "hosted_native_w8a8_rdna" for n in ("auto17", "int817")]
    f, s = shas(arm(o, "free")), shas(arm(o, "auto17"))
    same = bool(f) and all(s.get(i) == x for i, x in f.items())
    return all(ok) and same, f"loaded on the route {ok}; pictures equal to the resident ones {same}: {f} {s}"


def head_is_fixed(head):
    return state_is_fixed("head", head)


def table(obs):
    L = ["| state | arm | verdict | load s | images s | layout | placement | GPU peak | host peak | files GB |", "|---|---|---|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        for n, r in ((obs.get(st) or {}).get("arms") or {}).items():
            p = r.get("peaks") or {}
            g = max([x.get("gpu_used", 0) for x in p.values()] or [0]); m = max([x.get("private", x.get("rss", 0)) for x in p.values()] or [0])
            L.append(f"| {st} | {n} | {r.get('verdict')} | {r.get('load_s')} | {[i['s'] for i in r.get('images') or []]} | {layout(r)} | {(r.get('report') or {}).get('plan_placement')} | {g} | {m} | {r.get('hf_gb')} |")
            L.append(f"\n{st} {n}: {json.dumps(r.get('images'))} stop {json.dumps(r.get('stop'))} unload {json.dumps(r.get('unload'))} error {str(r.get('load_error') or r.get('error'))[:500]} status {json.dumps(r.get('status'))}\n")
    return "\n".join(L)
