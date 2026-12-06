"""Diagnostic criteria for the gfx1151 Studio end-to-end A/B (probes/i8k_e2e_probe.py): gates that every arm ran from
its own checkout on ROCm and finished; the speed / LPIPS comparison is computed from the artifact (DIAGNOSTIC)."""

TITLE = "gfx1151 Studio INT8 FLUX.3 klein base / klein / Qwen-Image-2.1 end to end, base vs head"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu"]


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ck = str(o.get("checkout", "")).replace("\\", "/").lower()
        arms = o.get("arms") or {}
        bad = []
        for an, r in arms.items():
            mf = str(r.get("module_file", "")).replace("\\", "/").lower()
            if not (r.get("done") and ck and mf.startswith(ck)):
                bad.append(f"{an}: rc {r.get('rc')} done {r.get('done')} errors {str(r.get('errors'))[-300:]}")
        out.append((f"{name}: every arm finished from its own checkout", bool(arms) and not bad,
                    f"{len(arms)} arms; " + ("; ".join(bad) if bad else "all done")))
    return out


def head_is_worse(base, head):
    return False, "diagnostic: s/step, encode time and LPIPS are computed from the artifact"


def _sps(r, tag_prefix):
    v = [x.get("s_per_step") for x in r.get("renders", []) if x.get("timed") and x["tag"].startswith(tag_prefix)]
    v = [x for x in v if x]
    return f"{min(v):.3f}-{max(v):.3f}" if v else "-"


def table(obs):
    rows = ["| state | arm | rc | transformer / TE | N=1 s/step | N=4 s/step | load s |", "|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        for an, r in ((obs.get(st) or {}).get("arms") or {}).items():
            q = (r.get("renders") or [{}])[-1]
            rows.append(f"| {st} | {an} | {r.get('rc')} | {q.get('transformer_quant')} / {q.get('text_encoder_quant')} | "
                        f"{_sps(r, 'n1_')} | {_sps(r, 'n4')} | {r.get('load_s')} |")
    return "\n".join(rows)
