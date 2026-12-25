#!/usr/bin/env python3
"""Same picture files and no crash with the head's memory planner as with the base's, on a Vulkan GPU."""
TITLE = "stable-diffusion.cpp pictures on Vulkan, base ggml planner versus head"
MODE = "regression"
NEEDS = ["gpu", "vulkan", "nvidia", "multi_gpu"]
N_SCENES = 7


def states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def stable(runs):
    return len(runs) == 2 and all(r["rc"] == 0 and r["sha"] for r in runs) and runs[0]["sha"] == runs[1]["sha"]


def gates(obs):
    base, head = obs.get("base") or {}, obs.get("head") or {}
    bs = base.get("scenes") or {}
    runs = [r for v in states(obs).values() for rs in (v.get("scenes") or {}).values() for r in rs]
    out = [(f"{n}: probe had no error", not v.get("error"), (v.get("error") or "")[-300:]) for n, v in states(obs).items()]
    out.append(("base renders every scene, twice the same", len(bs) == N_SCENES and all(stable(r) for r in bs.values()),
                ", ".join(k for k, r in bs.items() if not stable(r))))
    out.append(("untouched release == rebuilt base", bool(bs.get("sd15_512")) and (base.get("stock") or {}).get("sha") == bs["sd15_512"][0]["sha"],
                str((base.get("stock") or {}).get("sha"))))
    out.append(("every run used a Radeon through Vulkan", bool(runs) and all(any("AMD" in s or "Radeon" in s for s in r["vulkan"]) for r in runs),
                str(runs[0]["vulkan"] if runs else "")))
    out.append(("only the head checks the graph", base.get("checks_graph") is False and head.get("checks_graph") is True, ""))
    out.append(("--max-vram cut the graph", max([r["segments"] for k in ("sd15_max_vram", "zimage_cfg_max_vram") for r in bs.get(k, [])] or [0]) > 1, ""))
    return out


def table(obs):
    rows = ["| scene | state | files | plans | asks | other graph | segments | secs |", "|---|---|---|---|---|---|---|---|"]
    for n, v in states(obs).items():
        for k, rs in (v.get("scenes") or {}).items():
            c = lambda f: " / ".join(str(r[f]) for r in rs)
            rows.append(f"| {k} | {n} | {' / '.join(','.join(r['sha']) or 'none' for r in rs)} | {c('plans')} | {c('asks')} | {c('other_graph')} | {c('segments')} | {c('secs')} |")
    return "\n".join(rows)


def head_is_worse(base, head):
    hs = head.get("scenes") or {}
    bad = [k for k, r in (base.get("scenes") or {}).items() if not stable(hs.get(k) or []) or hs[k][0]["sha"] != r[0]["sha"]]
    return bool(bad), ", ".join(bad) or "every picture is the same file"
