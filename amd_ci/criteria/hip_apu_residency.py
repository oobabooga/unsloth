"""Criteria: base plans more free memory than WDDM keeps resident for HIP on the APU (a fill of the
planned amount fails), head plans to the ceiling (the same fill succeeds)."""

from __future__ import annotations

TITLE = "Windows HIP APU: planned free versus what the adapter keeps resident"
MODE = "differential"
NEEDS = ["gpu", "windows_rocm_wddm", "nvidia", "multi_gpu"]


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def gates(obs):
    st = _states(obs)
    out = [("every state planned a free reading",
            all(v.get("planned_free_mib") for v in st.values()),
            ", ".join(f"{n}={v.get('planned_free_mib')}" for n, v in st.items()))]
    out.append(("every state ran the fill", all("fill" in v for v in st.values()),
                ", ".join(f"{n}={'fill' in v}" for n, v in st.items())))
    return out


def table(obs):
    rows = ["| state | planned free MiB | used MiB | shared cap MiB | auto ctx cap | binary vulkan | fill target | fill ok | error |",
            "|---|---|---|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        f = v.get("fill") or {}
        rows.append(f"| {n} | {v.get('planned_free_mib')} | {v.get('adapter_used_mib')} | "
                    f"{v.get('shared_cap_free_mib')} | {v.get('auto_ctx_cap')} | {v.get('is_vulkan')} | "
                    f"{f.get('target_mib')} | {f.get('ok')} | {str(f.get('error', ''))[:120]} |")
    return "\n".join(rows)


def base_shows_defect(state):
    f = state.get("fill") or {}
    return (f.get("ok") is False), f"fill of base plan {f.get('target_mib')} MiB: {f.get('error')}"


def head_is_fixed(state):
    f = state.get("fill") or {}
    ok = f.get("ok") is True
    return ok, f"fill of plan {f.get('target_mib')} MiB ok={f.get('ok')} {f.get('error', '')}"
