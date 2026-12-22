"""Streamed MiniMax-H3-Image on the RDNA int8 kernels, 17 GB budget on gfx1151."""
import json

KIND = "h3irs"
TITLE = "MiniMax-H3-Image int8 on Windows with 32 GB of RAM (gfx1151, RAM locked)"
MODE = "differential"
NEEDS = ["gpu", "rocm"]


def arm(o, n):
    return ((o or {}).get("arms") or {}).get(n) or {}


def layout(r):
    return (r.get("report") or {}).get("layout")


def shas(r, tag = ""):
    return {i["i"]: i["sha"] for i in r.get("images") or [] if i.get("tag", "") == tag}


def gates(obs):
    b = arm(obs.get("head"), "auto32").get("ballast") or {}
    return [("system RAM was locked down to about 44 GB", b.get("locked", 0) > 50 and b.get("avail_gb", 999) < 47, str(b))]


def base_shows_defect(base):
    r = arm(base, "auto32")
    return r.get("verdict") != "ok" or layout(r) != "hosted_native_w8a8_rdna", str([r.get("verdict"), layout(r), str(r.get("load_error"))[:300]])


def head_is_fixed(head):
    r = [arm(head, n) for n in ("auto32", "int832")]
    return all(x.get("verdict") == "ok" for x in r), str([(x.get("verdict"), layout(x), str(x.get("load_error") or x.get("error"))[:300]) for x in r])


def table(obs):
    L = ["| state | arm | verdict | load s | images s | layout | placement | GPU peak | host peak | files GB |", "|---|---|---|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        for n, r in ((obs.get(st) or {}).get("arms") or {}).items():
            p = r.get("peaks") or {}
            g = max([x.get("gpu_used", 0) for x in p.values()] or [0]); m = max([x.get("private", x.get("rss", 0)) for x in p.values()] or [0])
            L.append(f"| {st} | {n} | {r.get('verdict')} | {r.get('load_s')} | {[i['s'] for i in r.get('images') or []]} | {layout(r)} | {(r.get('report') or {}).get('plan_placement')} | {g} | {m} | {r.get('hf_gb')} |")
            L.append(f"\n{st} {n}: {json.dumps(r.get('images'))} stop {json.dumps(r.get('stop'))} unload {json.dumps(r.get('unload'))} error {str(r.get('load_error') or r.get('error'))[:500]} status {json.dumps(r.get('status'))} ballast {json.dumps(r.get('ballast'))} peaks {json.dumps(r.get('peaks'))}\n")
    return "\n".join(L)
