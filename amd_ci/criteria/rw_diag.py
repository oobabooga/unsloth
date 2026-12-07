"""Diagnostic criteria for the rotq 4 vs 8 warp sweep (probes/rw_probe.py): records, never judges a fix. Gates: each
state ran on ROCm gfx1151 from its own checkout with the RDNA kernels prepared under the stock Triton. Informational."""

TITLE = "gfx1151 rotq_rows 4 vs 8 warps per Triton release, RDNA kernel probe time"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu"]  # Windows: the job's own selector


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ck = str(o.get("checkout", "")).replace("\\", "/").lower()
        runs = [r for k, r in sorted((o.get("runs") or {}).items()) if k.endswith("_warm")]
        good = [r for r in runs if str(r.get("arch", "")).startswith("gfx1151") and bool(r.get("hip"))
                and r.get("prepare") is True and bool(r.get("done")) and bool(ck)
                and str(r.get("module_file", "")).replace("\\", "/").lower().startswith(ck)]
        ok = bool(good)
        r = good[0] if good else (runs[0] if runs else {})
        out.append((f"{name}: a warm sweep ran on ROCm gfx1151 with the RDNA kernels, from its own checkout", ok,
                    f"arch {r.get('arch')} prepare {r.get('prepare')} done {r.get('done')} module {r.get('module_file')} "
                    f"rc {r.get('rc')} errors {str(r.get('errors'))[:300]}"))
    return out


def head_is_worse(base, head):
    return False, "diagnostic sweep: numbers in the artifact (rw_*.json)"


def table(obs):
    rows = ["| state | run | triton | prepare s | rotq warps shipped | 8/4 ratios | bit-equal |", "|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        for key, r in (((obs.get(st) or {}).get("runs")) or {}).items():
            rq = r.get("rotq", [])
            rows.append(f"| {st} | {key} | {r.get('triton')} | {r.get('prepare_s')} | {r.get('rotq_warps_shipped')} | "
                        f"{[x.get('ratio_8_over_4') for x in rq]} | {all(x.get('q_equal') and x.get('s_equal') for x in rq) if rq else None} |")
    return "\n".join(rows)
