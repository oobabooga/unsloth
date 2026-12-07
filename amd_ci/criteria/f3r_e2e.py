"""Diagnostic criteria for the gfx1151 FLUX.3 Klein int8 eager RoPE kernel A/B (probes/f3r_probe.py): gates that every
arm ran from its own checkout on ROCm and finished; s/step, engagement counts and pixel md5 are tabled here and
judged from the artifact (DIAGNOSTIC)."""

TITLE = "gfx1151 FLUX.3 Klein eager: FLUX.3 RoPE / Q-K norm+RoPE kernels on ROCm, base vs head"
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
                bad.append(f"{an}: rc {r.get('rc')} done {r.get('done')} errors {str(r.get('errors'))[-400:]}")
        out.append((f"{name}: every arm finished from its own checkout", bool(arms) and not bad,
                    f"{len(arms)} arms; " + ("; ".join(bad) if bad else "all done")))
    return out


def head_is_worse(base, head):
    return False, "diagnostic: s/step, engagement and md5 are computed from the artifact"


def _med(v):
    v = sorted(x for x in v if x)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def table(obs):
    rows = ["| state | arm | target / quant | installed | mode | s/step (median, n) | md5 | counted rope / qk fused / qk stock |",
            "|---|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        for an, r in ((obs.get(st) or {}).get("arms") or {}).items():
            cnt = "; ".join(f"{k}:{v.get('rope')}/{v.get('qk_fused')}/{v.get('qk_stock')}"
                           for k, v in (r.get("counted") or {}).items())
            modes = {}
            for x in r.get("renders", []):
                if x.get("timed"):
                    modes.setdefault(x.get("mode") or "default", []).append(x)
            for mode, xs in modes.items():
                sps = [x.get("s_per_step") for x in xs]
                md5 = sorted({i.get("md5", "?")[:8] for x in xs for i in x.get("images", [])})
                m = _med(sps)
                rows.append(f"| {st} | {an} | {r.get('target')} / {r.get('quant')} | {r.get('installed_after_load')} | {mode} | "
                            f"{m if m is None else round(m, 4)} ({len(xs)}) | {','.join(md5)} | {cnt} |")
    return "\n".join(rows)
