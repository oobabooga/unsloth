"""Diagnostic criteria for the gfx1151 Z-Image-Turbo / MOSS-Image int8 (hosted ConvRot) shared RDNA act quant A/B
(probes/zmr_probe.py): gates that every arm ran from its own checkout on ROCm and finished; s/step, engagement
(native RDNA Linears, shared groups, counted rotq / GEMM launches), pixel md5 and max abs diff vs the base arm are
tabled here and judged from the artifact (DIAGNOSTIC)."""

TITLE = "gfx1151 Z-Image-Turbo / MOSS-Image int8 W8A8: one shared RDNA rotate + act quant per shared-input group"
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
    return False, "diagnostic: s/step, engagement and pixel diffs are computed from the artifact"


def _med(v):
    v = sorted(x for x in v if x)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def _census(c):
    if not isinstance(c, dict):
        return str(c)[:40]
    keys = ("rdna_native", "shared_qkv", "shared_ff", "eager_shared_qkv", "compile_shared_qkv")
    return " ".join(f"{k}={c[k]}" for k in keys if k in c)


def table(obs):
    rows = ["| state | arm | family | speed | env | census (load / end) | load spec | mode | s/step (median, n) | "
            "md5 | max abs vs ref | counted rotq/mm/shared | timed: new graphs, breaks, compiled modules |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        o = obs.get(st) or {}
        diffs = o.get("pixel_diff_vs_base") or {}
        for an, r in (o.get("arms") or {}).items():
            spec = r.get("patch_steps") if isinstance(r.get("patch_steps"), dict) else {}
            load = "; ".join(f"{k.split(':')[-1]}={(v or {}).get('status', '-')}" for k, v in spec.items()
                             if "load" in k) or "-"
            env = ",".join(f"{k.replace('UNSLOTH_', '')}={v}" for k, v in ((r.get("arm") or {}).get("env") or {}).items())
            cnt = "; ".join(f"{k}:{v.get('rotq')}/{v.get('mm')}/{v.get('shared')}"
                            for k, v in (r.get("counted") or {}).items())
            cen = f"{_census(r.get('census_load'))} / {_census(r.get('census_end'))}"
            d = diffs.get(an) or {}
            modes = {}
            for x in r.get("renders", []):
                if x.get("timed"):
                    modes.setdefault(x.get("mode") or "default", []).append(x)
            if not modes:
                rows.append(f"| {st} | {an} | {r.get('family')} | {r.get('speed')} | {env} | {cen} | {load} | - | - | - | - "
                            f"| {cnt} | - |")
            for mode, xs in modes.items():
                sps = [x.get("s_per_step") for x in xs]
                md5 = sorted({i.get("md5", "?")[:8] for x in xs for i in x.get("images", [])})
                m = _med(sps)
                mx = [p.get("max_abs") for p in d.get("renders", []) if (p.get("mode") or "default") == mode]
                dd = [x.get("dynamo_delta") or {} for x in xs]
                tier = (f"{sum(v.get('unique_graphs', 0) for v in dd)}, {sum(v.get('graph_breaks', 0) for v in dd)}, "
                        f"{sorted({x.get('compiled_modules') for x in xs}, key = str)}")
                rows.append(f"| {st} | {an} | {r.get('family')} | {r.get('speed')} | {env} | {cen} | {load} | {mode} | "
                            f"{m if m is None else round(m, 4)} ({len(xs)}) | {','.join(md5)} | "
                            f"{mx if mx else d.get('error', '-')} | {cnt} | {tier} |")
    return "\n".join(rows)
