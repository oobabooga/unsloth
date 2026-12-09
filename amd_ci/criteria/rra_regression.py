#!/usr/bin/env python3
"""Criteria for probes/rra_probe.py: Studio resident-group readahead, base vs head load + render (regression).

Head is worse when: a head arm fails to load or render; head pixels differ from base at the same seed (when the base
A/A pair itself differs, judged on max abs pixel diff: head-vs-base may not exceed the base A/A diff); or the head's
median load seconds exceed the base median by more than max(base A/A spread, 5%).
Gates (a miss is INCONCLUSIVE, not a regression): gfx1151, weights fetched, every base arm loaded and rendered,
every arm imported diffusion_memory from its own tree, the readahead module present at head only.
"""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151: Studio resident-group readahead, base vs head cold load + 1024px render (FLUX.3 Klein, exclusive GPU)"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "discrete_gpu", "multi_gpu", "windows"]
MIN_TOL = 0.05
BASE, HEAD = ("B1", "B2"), ("H1", "H2")


def _arms(head: dict) -> dict:
    return head.get("arms") or {}


def _ok(rec: dict) -> bool:
    return rec.get("verdict") == "ok" and rec.get("rc") == 0 and bool(rec.get("pixel_sha256"))


def _loads(head: dict, tags) -> list:
    return [_arms(head)[t]["load_s"] for t in tags if t in _arms(head) and _ok(_arms(head)[t])]


def _engaged(rec: dict) -> int:
    return sum(1 for r in rec.get("readahead") or [] if r.get("engaged"))


def gates(obs: dict) -> list:
    head = obs.get("head") or {}
    arms = _arms(head)
    w = arms.get("W") or {}
    out = [("weights fetched token-free", (head.get("fetch") or {}).get("rc") == 0,
            f"{(head.get('fetch') or {}).get('gib')} GiB in {(head.get('fetch') or {}).get('seconds')} s"),
           ("gfx1151", "gfx1151" in str(w.get("arch") or (arms.get("B1") or {}).get("arch")),
            str(w.get("arch") or (arms.get("B1") or {}).get("arch"))),
           ("every base arm loaded and rendered", all(_ok(arms.get(t) or {}) for t in BASE),
            "; ".join(f"{t}: {(arms.get(t) or {}).get('verdict')} rc {(arms.get(t) or {}).get('rc')} "
                      f"{str((arms.get(t) or {}).get('error'))[:200]}" for t in BASE)),
           ("every arm imported diffusion_memory from its own tree",
            bool(arms) and all(r.get("own_tree") for r in arms.values()),
            "; ".join(f"{t}: {r.get('dm_file')}" for t, r in arms.items())),
           ("readahead module at head only",
            bool(head.get("readahead_module")) and head.get("base_readahead_module") is False
            and all(bool(arms.get(t, {}).get("readahead_module")) == (t in HEAD) for t in BASE + HEAD),
            f"head {head.get('readahead_module')} base {head.get('base_readahead_module')}"),
           ("page cache drop took effect before each arm",
            all((r.get("drop") or {}).get("files", 0) > 0 for r in arms.values()),
            "; ".join(f"{t}: Cached {(r.get('drop') or {}).get('cached_before_mib')} -> "
                      f"{(r.get('drop') or {}).get('cached_after_mib')} MiB" for t, r in arms.items()))]
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    arms = _arms(head)
    bad = [t for t in HEAD if not _ok(arms.get(t) or {})]
    if bad:
        return True, "head arm failed: " + "; ".join(f"{t}: {str((arms.get(t) or {}).get('error'))[:300]}" for t in bad)
    bsha = {arms[t]["pixel_sha256"] for t in BASE}
    hsha = {arms[t]["pixel_sha256"] for t in HEAD}
    mx = head.get("max_abs") or {}
    if len(bsha) == 1:
        if hsha != bsha:
            return True, f"head pixels differ from base at seed 1234 (max abs {[mx.get(k) for k in ('H1-B1', 'H2-B1')]})"
        pix = "head pixels bit-identical to base"
    else:
        aa = mx.get("B1-B2")
        hv = [mx.get(k) for k in ("H1-B1", "H2-B1", "H1-B2", "H2-B2")]
        if not isinstance(aa, int) or not all(isinstance(x, int) for x in hv):
            return True, f"pixel diff not computable: A/A {aa}, head {hv}"
        if min(hv) > aa:
            return True, f"head-vs-base max abs pixel diff {hv} exceeds base A/A {aa}"
        pix = f"base A/A differs (max abs {aa}); head-vs-base max abs {hv} within it"
    b, h = _loads(head, BASE), _loads(head, HEAD)
    bm, hm = st.median(b), st.median(h)
    spread = (max(b) - min(b)) / bm
    tol = max(spread, MIN_TOL)
    detail = (f"{pix}; load median head {hm:.1f} s vs base {bm:.1f} s ({100 * (hm / bm - 1):+.1f}%, tolerance "
              f"{100 * tol:.1f}% = max(A/A {100 * spread:.1f}%, 5%))")
    if hm > bm * (1 + tol):
        return True, "head load slower: " + detail
    return False, detail


def _f(x, nd = 1):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def table(obs: dict) -> str:
    head = obs.get("head") or {}
    arms = _arms(head)
    L = ["| arm | tree | load s | kgr calls | kgr MiB | kgr s | readahead engaged (calls) | readahead read MiB | "
         "readahead log lines | steps | render s | pixel sha256 | cache drop MiB |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, r in arms.items():
        kg = r.get("kgr") or []
        fin = [x["finish"] for x in r.get("readahead") or [] if "finish" in x]
        drop = r.get("drop") or {}
        L.append(f"| {t} | {r.get('side')} | {_f(r.get('load_s'))} | {len(kg)} | "
                 f"{sum((x.get('kept_mib') or 0) for x in kg)} | {_f(sum(x.get('s') or 0 for x in kg), 2)} | "
                 f"{_engaged(r)} ({len([x for x in r.get('readahead') or [] if 'engaged' in x])}) | "
                 f"{sum(x.get('read_mib', 0) for x in fin) if fin else '-'} | {len(r.get('readahead_log_lines') or [])} | "
                 f"{r.get('steps')} | {_f(r.get('render_s'), 2)} | {str(r.get('pixel_sha256'))[:16]} | "
                 f"{drop.get('cached_before_mib')} -> {drop.get('cached_after_mib')} |")
    L.append("")
    L.append(f"- max abs pixel diffs: {head.get('max_abs')}")
    for t, r in arms.items():
        L.append(f"- {t}: status {r.get('status')}; kgr rows {(r.get('kgr') or [])[:6]}; readahead {r.get('readahead')}")
        for line in (r.get("readahead_log_lines") or [])[:4]:
            L.append(f"  - {t} log: {line[:300]}")
        if r.get("verdict") != "ok":
            L.append(f"  - {t} FAILED rc {r.get('rc')}: {str(r.get('error'))[:500]}")
    return "\n".join(L)
