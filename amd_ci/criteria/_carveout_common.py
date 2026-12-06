from __future__ import annotations

RESERVE = 1024


def states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_") and isinstance(v, dict)}


def dev0(rows):
    return next((r for r in rows or [] if r and r[0] == 0), None)


def gates(obs):
    out = []
    for n, v in states(obs).items():
        out.append((f"{n}: probe ran", "error" not in v, v.get("error", "")))
        out.append((f"{n}: gfx1151", str(v.get("arch") or "").startswith("gfx1151"), str(v.get("arch"))))
        out.append((f"{n}: device 0 is a shared ROCm APU (cap path reached)", 0 in (v.get("unified_ids") or []), str(v.get("unified_ids"))))
        out.append((f"{n}: forced cap binds", (v.get("hip_free_mib") or 0) > (v.get("forced_avail_mib") or 0) > 0,
                    f"hip {v.get('hip_free_mib')} > forced {v.get('forced_avail_mib')}"))
        out.append((f"{n}: forced reading present", dev0(v.get("forced")) is not None, str(v.get("forced"))))
    return out


def table(obs):
    rows = ["| state | hip free | avail | registry carve-out | WDDM used | carve free (indep) | PR reader (first s / cached s) | natural dev0 | forced avail | forced dev0 |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for n, v in states(obs).items():
        pr = (f"{v.get('pr_reader_first')} ({v.get('pr_reader_first_s')}s / {v.get('pr_reader_cached_s')}s)"
              if v.get("has_pr_reader") else "absent")
        rows.append(f"| {n} | {v.get('hip_free_mib')} | {v.get('avail_mib')} | {v.get('registry_carve_out_mib')} | "
                    f"{v.get('wddm_used_mib')} | {v.get('indep_carve_free_mib')} | {pr} | {dev0(v.get('natural'))} | "
                    f"{v.get('forced_avail_mib')} | {dev0(v.get('forced'))} |")
    return "\n".join(rows)
