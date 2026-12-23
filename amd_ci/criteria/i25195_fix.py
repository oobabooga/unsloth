"""Criteria for probes/i25195_fix_probe.py on a torch whose fused kernels take a head of 512 (#25195)."""
TITLE = "gfx1151 Linux: heads wider than 256 through Unsloth, before and after"
MODE = "differential"
NEEDS = ["gpu", "rocm", "linux", "nvidia", "discrete_gpu", "windows"]
TOL = 0.05


def _t(o, n):
    return ((o or {}).get("tasks") or {}).get(n) or {}


def _off(e):
    return any(i == "nonfinite" or i > TOL for i in e or ["nonfinite"])


def kernels_wrong(o, n, d = 512):
    return [r for r in _t(o, n).get("rows") or [] if r["d"] == d and (r.get("error") or _off(r.get("err")))]


def fwd_wrong(o):
    f = ((_t(o, "g4").get("tasks") or {}).get("fwd") or {}).get("fwd") or {}
    return None if "top1_agree" not in f else (not f["finite"] or f["top1_agree"] < 0.98)


def vae_wrong(o):
    v = _t(o, "vae")
    out = [n for n in ("studio_decode_bf16", "studio_decode_fp32") if (v.get(n) or {}).get("psnr_vs_math", 0) < 35]
    e = (v.get("trainer_encode_fp32") or {}).get("rel_err")
    return out + (["trainer_encode_fp32"] if e is None or e == "nonfinite" or e > TOL else [])


def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        out.append((f"{s}: every task finished", bool(o.get("tasks")) and not o.get("error") and
                    all(not t.get("error") and t.get("rc") == 0 for t in o["tasks"].values()),
                    f"{o.get('error')} {[(n, t.get('rc'), t.get('error')) for n, t in (o.get('tasks') or {}).items()]}"))
        for n in ("core", "studio"):
            if n in (o.get("tasks") or {}):
                k = _t(o, n)
                out.append((f"{s}: {n} ran on gfx1151", str(k.get("arch", "")).startswith("gfx1151"), k.get("torch")))
    return out


def base_shows_defect(o):
    v, c, f = vae_wrong(o), kernels_wrong(o, "core"), fwd_wrong(o)
    return bool(v or c or f), f"VAE paths wrong {v}; Core head-512 cases wrong {len(c)}; Gemma 4 forward wrong {f}"


def head_is_fixed(o, base = None):
    v, c, s, f = vae_wrong(o) if _t(o, "vae") else [], kernels_wrong(o, "core"), kernels_wrong(o, "studio"), fwd_wrong(o)
    n = kernels_wrong(o, "core", 256)
    return not (v or c or s or f or n), f"VAE wrong {v}; head-512 wrong core {len(c)} studio {len(s)}; head-256 wrong {len(n)}; Gemma 4 forward wrong {f}"


def table(obs):
    L = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        v = _t(o, "vae")
        L += [f"### {s} {v.get('torch') or _t(o, 'core').get('torch')}", "", "| VAE arm | PSNR vs math / rel err | finite | ms | ops |", "|---|---|---|---|---|"]
        for n in ("stock_decode_bf16", "studio_decode_bf16", "studio_decode_fp32", "stock_encode_fp32", "trainer_encode_fp32"):
            r = v.get(n) or {}
            L.append(f"| {n} | {r.get('psnr_vs_math', r.get('rel_err'))} | {r.get('finite')} | {r.get('ms_median')} | {r.get('ops')} |")
        L += ["", f"compile decode {v.get('decode_compile_allowed')}, latent salt {v.get('latent_cache_salt')!r}", ""]
        L += ["| guard | d | S | mask | gqa | how | err out, dq, dk, dv | ms | ops |", "|---|---|---|---|---|---|---|---|---|"]
        for n in ("core", "studio"):
            for r in _t(o, n).get("rows") or []:
                L.append(f"| {n} | {r['d']} | {r['S']} | {r['mask']} | {r['gqa']} | {r['how']} | {r.get('err') or r.get('error')} | {r.get('ms')} | {[x.replace('_scaled_dot_product_', '') for x in r.get('ops') or []]} |")
        L.append("")
        for g in ("g4", "g4c"):
            for n, t in (_t(o, g).get("tasks") or {}).items():
                L.append(f"- {g} {n}: {t.get('fwd') or {k: v for k, v in (t.get('train') or {}).items() if k in ('losses', 'step_ms_median', 'peak_gib', 'attn_impl')}} {t.get('error', '')}")
        L.append("")
    return "\n".join(L)
