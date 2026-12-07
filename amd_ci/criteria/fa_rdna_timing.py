#!/usr/bin/env python3
"""Criteria: does classing gfx1151 as RDNA in flash-attn's Triton AMD backend (Studio's pinned build) speed up
attention without changing accuracy, and does the head's Studio entry apply it? Judges probes/fa_rdna_probe.py.

Per cell, medians over rounds of each arm's per-round median. Noise = max(2 * |stock#aa / stock - 1|, 3%).
A gain counts only when the median ratio clears the noise AND every rdna sample beats every stock / stock#aa sample.
Accuracy: rdna's max-abs and mean-abs vs the fp32 reference may not exceed stock's by more than 25% / 10%.

base_shows_defect: base's studio arm is not RDNA-classed on gfx1151, and rdna_forced is a real gain over stock at some
forward cell with accuracy unchanged.
head_is_fixed: head's studio arm is RDNA-classed, its outputs are bitwise equal to rdna_forced, it is a real gain
over stock wherever rdna_forced is, and no cell (fwd or fwd+bwd) is slower than stock beyond noise.
"""

from __future__ import annotations

import statistics

TITLE = "gfx1151: flash-attn Triton AMD backend classed RDNA (timing, exclusive GPU)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows", "windows_rocm_wddm", "nvidia", "discrete_gpu", "multi_gpu"]
ARMS = ("stock", "stock#aa", "rdna_forced", "cfg32", "studio")


def _states(obs: dict) -> dict:
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _cells(state: dict) -> dict:
    """(kind, tokens) -> {arm: [per-round medians]}, plus round-0 accuracy and sha per arm."""
    cells: dict = {}
    for rnd in state.get("rounds", []):
        for arm, res in rnd.get("arms", {}).items():
            for c in res.get("cells", []):
                key = (c["kind"], c["tokens"])
                d = cells.setdefault(key, {"t": {}, "acc": {}, "sha": {}, "finite": {}})
                d["t"].setdefault(arm, []).append(c["median_ms"])
                d["finite"][arm] = d["finite"].get(arm, True) and c.get("finite", False)
                if "max_abs_vs_fp32" in c or "grad_max_abs_vs_fp32" in c:
                    d["acc"][arm] = c
                if "out_sha256" in c:
                    d["sha"].setdefault(arm, set()).add(c["out_sha256"])
    return cells


def _med(d: dict, arm: str):
    return statistics.median(d["t"][arm]) if d["t"].get(arm) else None


def _noise(d: dict) -> float:
    a, b = _med(d, "stock"), _med(d, "stock#aa")
    return max(2 * abs(b / a - 1), 0.03) if a and b else 1.0


def _real_gain(d: dict, fast: str) -> bool:
    f, s = d["t"].get(fast), d["t"].get("stock", []) + d["t"].get("stock#aa", [])
    if not f or not s:
        return False
    return statistics.median(f) < _med(d, "stock") * (1 - _noise(d)) and max(f) < min(s)


def _slower(d: dict, arm: str) -> bool:
    m = _med(d, arm)
    return m is None or m > _med(d, "stock") * (1 + _noise(d))


def _acc_ok(d: dict, arm: str) -> bool:
    a, s = d["acc"].get(arm), d["acc"].get("stock")
    if not a or not s or not d["finite"].get(arm):
        return False
    if "max_abs_vs_fp32" in s:
        return (a["max_abs_vs_fp32"] <= s["max_abs_vs_fp32"] * 1.25 + 1e-6
                and a["mean_abs_vs_fp32"] <= s["mean_abs_vs_fp32"] * 1.10 + 1e-7)
    return all(a["grad_max_abs_vs_fp32"][n] <= s["grad_max_abs_vs_fp32"][n] * 1.25 + 1e-6 for n in "qkv")


def _studio_family(state: dict):
    fams = {r["arms"].get("studio", {}).get("backend_arch", {}).get("family") for r in state.get("rounds", [])}
    return fams.pop() if len(fams) == 1 else f"mixed {sorted(map(str, fams))}"


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    st = _states(obs)
    out = []
    archs = {k: {r["arms"].get("stock", {}).get("device_arch") for r in v.get("rounds", [])} for k, v in st.items()}
    out.append(("runner is gfx1151 in every state", all(a == {"gfx1151"} for a in archs.values()), str(archs)))
    out.append(("every arm ran without error in every state", all(not v.get("errors") and v.get("rounds")
                                                                  for v in st.values()),
                "; ".join(f"{k}: {v.get('errors')[:3]}" for k, v in st.items())))
    out.append(("at least 3 rounds per state", all(len(v.get("rounds", [])) >= 3 for v in st.values()),
                ", ".join(f"{k}={len(v.get('rounds', []))}" for k, v in st.items())))
    fams = {k: {r["arms"].get("stock", {}).get("backend_arch", {}).get("family") for r in v.get("rounds", [])}
            for k, v in st.items()}
    forced = {k: {r["arms"].get("rdna_forced", {}).get("backend_arch", {}).get("family") for r in v.get("rounds", [])}
              for k, v in st.items()}
    out.append(("stock arm is not RDNA-classed and rdna_forced is, in every state",
                all(f == {None} for f in fams.values()) and all(f == {"rdna"} for f in forced.values()),
                f"stock={fams} rdna_forced={forced}"))
    aa = all(d["sha"].get("stock") and d["sha"].get("stock") == d["sha"].get("stock#aa")
             for v in st.values() for (kind, _), d in _cells(v).items() if kind == "fwd")
    out.append(("A/A arm bitwise equal to stock (deterministic kernel)", aa, "per fwd cell"))
    return out


def table(obs: dict) -> str:
    st = _states(obs)
    rows = ["| state | kind | S | rounds | stock ms | A/A ms | noise | rdna_forced ms | rdna/stock | cfg32 ms | "
            "studio ms | studio/stock | studio family | max-abs fp32 stock / rdna / studio / SDPA bf16 | "
            "mean-abs stock / rdna | studio==rdna bits |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in st.items():
        fam = _studio_family(v)
        for (kind, S), d in sorted(_cells(v).items()):
            m = {a: _med(d, a) for a in ARMS}
            f = lambda x: f"{x:.2f}" if x is not None else "-"  # noqa: E731
            acc = d["acc"]
            if kind == "fwd":
                mx = " / ".join(f"{acc.get(a, {}).get('max_abs_vs_fp32', float('nan')):.4g}"
                                for a in ("stock", "rdna_forced", "studio"))
                mx += f" / {acc.get('stock', {}).get('sdpa_bf16_max_abs_vs_fp32', float('nan')):.4g}"
                mn = " / ".join(f"{acc.get(a, {}).get('mean_abs_vs_fp32', float('nan')):.3g}"
                                for a in ("stock", "rdna_forced"))
            else:
                mx = " / ".join(str({n: round(x, 4) for n, x in acc.get(a, {}).get('grad_max_abs_vs_fp32', {}).items()})
                                for a in ("stock", "rdna_forced", "studio"))
                mn = ""
            same = (d["sha"].get("studio") == d["sha"].get("rdna_forced")) if kind == "fwd" else "-"
            ratio = lambda a: (f"{m[a] / m['stock']:.3f}{' *' if _real_gain(d, a) else ''}"  # noqa: E731
                               if m[a] and m["stock"] else "-")
            rows.append(f"| {name} | {kind} | {S} | {len(d['t'].get('stock', []))} | {f(m['stock'])} | "
                        f"{f(m['stock#aa'])} | {_noise(d):.3f} | {f(m['rdna_forced'])} | {ratio('rdna_forced')} | "
                        f"{f(m['cfg32'])} ({ratio('cfg32')}) | {f(m['studio'])} | {ratio('studio')} | {fam} | {mx} | "
                        f"{mn} | {same} |")
    for name, v in st.items():
        r0 = (v.get("rounds") or [{}])[0].get("arms", {})
        rows.append("")
        rows.append(f"{name}: fwd config stock={r0.get('stock', {}).get('fwd_config')} "
                    f"rdna={r0.get('rdna_forced', {}).get('fwd_config')} studio={r0.get('studio', {}).get('fwd_config')}"
                    f"; studio_has_hook={r0.get('studio', {}).get('studio_has_hook')} "
                    f"finders={r0.get('studio', {}).get('studio_finders')}; flash_attn={r0.get('stock', {}).get('flash_attn_version')} "
                    f"preinstalled={v.get('flash_attn_preinstalled')}")
    rows.append("")
    rows.append("`*` = real gain: median ratio clears the A/A noise and no sample overlaps stock / A/A.")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    if _studio_family(base) == "rdna":
        return False
    return any(kind == "fwd" and _real_gain(d, "rdna_forced") and _acc_ok(d, "rdna_forced")
               for (kind, _), d in _cells(base).items())


def head_is_fixed(head: dict) -> bool:
    if _studio_family(head) != "rdna":
        return False
    cells = _cells(head)
    if not cells:
        return False
    for (kind, _), d in cells.items():
        if not _acc_ok(d, "studio") or _slower(d, "studio"):
            return False
        if kind == "fwd" and d["sha"].get("studio") != d["sha"].get("rdna_forced"):
            return False
        if _real_gain(d, "rdna_forced") and not _real_gain(d, "studio"):
            return False
    return True
