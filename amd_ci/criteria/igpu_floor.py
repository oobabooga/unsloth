"""Criteria for unslothai/unsloth#23351: the reasoning 32K floor must not push a Vulkan iGPU's layers to the CPU.

Pairs with probes/igpu_floor_probe.py. Defect (base): on a tight shared pool, Auto raises a dense
reasoning model (Qwen3-4B) to c=32768 and llama.cpp's fitter moves layers to the CPU. Fixed
(head / merge): Auto keeps the context it priced, every layer stays on the GPU, and decode is
not slower than base. Gates: the real Studio Vulkan probe classifies the gfx1151 device as a
shared-memory iGPU (the PR's gate is live on real hardware), every plan ran, and the
discrete-shaped control plans are byte identical across states.
"""

from __future__ import annotations

TITLE = "Vulkan iGPU (gfx1151): reasoning-floor raise vs layers on the GPU, base versus head"
MODE = "differential"
NEEDS = ["gpu", "vulkan", "integrated_gpu", "linux", "windows"]
DENSE = ("qwen3_4b_q4km", 3.5)
_CTX: dict = {}


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _launch(state, key):
    for r in state.get("launches") or []:
        if (r.get("model"), r.get("pool_gib")) == key:
            return r
    return {}


def _ctx(r):
    try:
        return int(r.get("ctx"))
    except (TypeError, ValueError):
        return None


def gates(obs):
    st = _states(obs)
    out = []
    rows = {n: [r for r in (v.get("real_rows") or []) if r.get("is_igpu")] for n, v in st.items()}
    out.append(("real Studio Vulkan probe reports the device as an iGPU in every state",
                bool(st) and all(rows.values()),
                "; ".join(f"{n}: {[(r.get('name'), r.get('free_mib'), r.get('total_mib')) for r in (v.get('real_rows') or [])]}" for n, v in st.items())))
    errs = [(n, s["model"], s["pool_gib"], s["shape"], s.get("error") or s.get("_rc"))
            for n, v in st.items() for s in (v.get("sweep") or []) if s.get("error") or s.get("_rc") != 0 or not s.get("argv")]
    out.append(("every plan produced a launch", bool(st) and not errs and all(v.get("sweep") for v in st.values()), str(errs[:6])))
    disc = {n: [(s["model"], s["pool_gib"], s["argv"] and [a for a in s["argv"] if "/" not in a and "\\" not in a])
                for s in (v.get("sweep") or []) if s["shape"] == "discrete"] for n, v in st.items()}
    vals = list(disc.values())
    out.append(("discrete-shaped control plans identical across states", bool(vals) and all(x == vals[0] for x in vals),
                f"{len(vals[0]) if vals else 0} cells per state"))
    launched = [(n, r.get("model"), r.get("decode_tps_median"), r.get("layers_gpu")) for n, v in st.items() for r in (v.get("launches") or [])]
    out.append(("every launch served and reported layers + decode", bool(launched) and all(t and lg is not None for _, _, t, lg in launched),
                str(launched)))
    _CTX["base"] = st.get("base") or {}
    return out


def table(obs):
    st = _states(obs)
    rows = ["| state | model | pool GiB | Auto ctx | KV | fit | layers on GPU | fit-target MiB | decode tok/s (median of 3) | runs |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for n, v in st.items():
        for r in v.get("launches") or []:
            runs = ", ".join(f"{x.get('decode_tps'):.2f}" for x in r.get("runs") or [] if x.get("decode_tps"))
            rows.append(f"| {n} | {r.get('model')} | {r.get('pool_gib')} | {r.get('ctx')} | {r.get('kv')} | {r.get('fit')} | "
                        f"{r.get('layers_gpu')}/{r.get('layers_total')} | {r.get('fit_target_mib')} | {r.get('decode_tps_median')} | {runs} |")
    rows += ["", "Plan sweep (iGPU row shape), Auto ctx/KV/fit per state:", "",
             "| model | pool GiB | " + " | ".join(st) + " |", "|---|---|" + "---|" * len(st)]
    first = next(iter(st.values()), {})
    for i, s in enumerate(first.get("sweep") or []):
        if s["shape"] != "igpu":
            continue
        cells = []
        for v in st.values():
            t = (v.get("sweep") or [])[i]
            cells.append(f"c={t.get('ctx')} kv={t.get('kv')} fit={t.get('fit')}")
        rows.append(f"| {s['model']} | {s['pool_gib']} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def base_shows_defect(base):
    r = _launch(base, DENSE)
    c, lg, lt = _ctx(r), r.get("layers_gpu"), r.get("layers_total")
    ok = c == 32768 and lg is not None and lt is not None and lg < lt
    return ok, f"base {DENSE}: c={c}, layers {lg}/{lt}, decode {r.get('decode_tps_median')}"


def head_is_fixed(head):
    r = _launch(head, DENSE)
    b = _launch(_CTX.get("base") or {}, DENSE)
    c, lg, lt = _ctx(r), r.get("layers_gpu"), r.get("layers_total")
    tps, btps = r.get("decode_tps_median"), b.get("decode_tps_median")
    ok = (c is not None and c < 32768 and lg is not None and lg == lt and tps and btps and tps >= btps * 0.98)
    return ok, f"head {DENSE}: c={c}, layers {lg}/{lt}, decode {tps} vs base {btps}"
