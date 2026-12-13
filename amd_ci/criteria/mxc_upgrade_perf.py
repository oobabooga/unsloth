#!/usr/bin/env python3
"""Criteria for probes/mxc_upgrade_perf_probe.py: the head installer upgrades the base's MXC in place, every
sandboxed call ran under MXC, nothing escaped the workdir, and tool-call latency did not regress."""

from __future__ import annotations

import statistics

TITLE = "MXC 1.1.0 -> 1.2.0 upgrade, tool-call latency and workdir escape, Windows 11 x64"
MODE = "regression"
NEEDS = ["windows"]
WXC = {"1.1.0": "6d466c6b0109bab4bcace6738e11f886d801ea977346db49707488fcbd3afc8a",
       "1.2.0": "9c2b91cee2a44e11b0b34a625effdbdfc241352385f720f2b309309289425f81"}
FFI_120 = "35f0f151b90c53b5a64bf250c7449b6691bcb3c77ccf879fba828f2a9aae65c8"
REL, ABS_MS = 0.15, 25.0


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _median(o, backend):
    ms = (((o.get("bench") or {}).get("backends") or {}).get(backend) or {}).get("ms") or []
    return statistics.median(ms[1:]) if len(ms) > 2 else None


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        inst = o.get("install") or {}
        out.append((f"{name}: installer exit 0", inst.get("rc") == 0, str(inst.get("output", ""))[-200:]))
        bench = o.get("bench") or {}
        for b, d in (bench.get("backends") or {}).items():
            recs = d.get("records") or []
            ok = bool(recs) and all(r.get("backend") == "mxc-processcontainer" and r.get("status") == "completed"
                                    and r.get("ffi") is (b == "ffi") for r in recs)
            out.append((f"{name}: {b} calls ran under MXC ({len(recs)})", ok and d.get("outputs_ok") == len(recs),
                        str(recs[:1])))
        if not bench.get("backends"):
            out.append((f"{name}: bench ran", False, str(o.get("bench_log", ""))[-300:]))
        for b, e in (bench.get("escape") or {}).items():
            out.append((f"{name}: {b} escape attempt ran (in-workdir control)", bool(e.get("control")),
                        str(e.get("error") or e.get("output", ""))[-200:]))
    base, head = obs.get("base") or {}, obs.get("head") or {}
    out.append(("base installed MXC 1.1.0", (base.get("install") or {}).get("wxc") == WXC["1.1.0"],
                str((base.get("install") or {}).get("wxc"))))
    out.append(("head started from the base's 1.1.0 install", (head.get("preinstalled") or {}).get("wxc") == WXC["1.1.0"],
                str((head.get("preinstalled") or {}).get("wxc"))))
    return out


def table(obs):
    rows = ["| state | pin | install s | upgrade | cli median ms | ffi median ms | escape leaks | errors |",
            "|---|---|---|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        inst, bench = o.get("install") or {}, o.get("bench") or {}
        ver = next((v for v, h in WXC.items() if h == inst.get("wxc")), str(inst.get("wxc"))[:12])
        pre = next((v for v, h in WXC.items() if h == (o.get("preinstalled") or {}).get("wxc")), "none")
        leaks = {b: e.get("leaked", e.get("error")) for b, e in (bench.get("escape") or {}).items()}
        cli, ffi = _median(o, "cli"), _median(o, "ffi")
        rows.append(f"| {name} | {ver} | {inst.get('seconds')} | {pre} -> {ver} | {cli} | {ffi} | {leaks} | "
                    f"{len(bench.get('errors') or [])} |")
    for name, o in _states(obs).items():
        for b, d in ((o.get("bench") or {}).get("backends") or {}).items():
            rows.append(f"\n{name} {b} ms: {d.get('ms')}")
    return "\n".join(rows)


def head_is_worse(base, head):
    bad = []
    inst = head.get("install") or {}
    if inst.get("wxc") != WXC["1.2.0"] or inst.get("ffi") != FFI_120:
        bad.append(f"head install is not MXC 1.2.0 + mxc_ffi.dll ({inst.get('wxc')}, {inst.get('ffi')})")
    for b, e in ((head.get("bench") or {}).get("escape") or {}).items():
        if e.get("leaked") or e.get("error"):
            bad.append(f"{b}: escape {e.get('leaked') or e.get('error')}")
    if (head.get("bench") or {}).get("errors"):
        bad.append(f"head bench errors: {head['bench']['errors'][:3]}")
    b_cli, h_cli, h_ffi = _median(base, "cli"), _median(head, "cli"), _median(head, "ffi")
    if b_cli is None or h_cli is None:
        bad.append("missing CLI timings")
    elif h_cli > b_cli * (1 + REL) + ABS_MS:
        bad.append(f"CLI tool call {h_cli:.0f} ms at head vs {b_cli:.0f} ms at base")
    if h_ffi is None:
        bad.append("head did not run the FFI backend")
    elif h_cli is not None and h_ffi > h_cli * (1 + REL) + ABS_MS:
        bad.append(f"FFI tool call {h_ffi:.0f} ms vs CLI {h_cli:.0f} ms at head")
    if bad:
        return True, "; ".join(bad)
    return False, f"CLI {b_cli:.0f} -> {h_cli:.0f} ms, FFI {h_ffi:.0f} ms; upgrade in place, no escapes"
