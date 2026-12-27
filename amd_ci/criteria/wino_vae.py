from __future__ import annotations

TITLE = "Wan / LTX-2 VAE decode through the Winograd kernels, base versus head"
MODE = "regression"
NEEDS = ["rocm", "gpu", "windows", "nvidia", "multi_gpu"]


def _s(o):
    return {k: v for k, v in o.items() if not k.startswith("_")}


def gates(obs):
    out = []
    for n, o in _s(obs).items():
        ks = o.get("kernels") or []
        if n != "head":
            continue
        out.append((f"{n}: gfx1151", "gfx1151" in str(o.get("arch")), str(o.get("arch"))))
        out.append((f"{n}: kernel cases ran", len(ks) == 9, str(len(ks))))
        out.append((f"{n}: Winograd ran in the kernel cases", any(k["winograd"] for k in ks), ""))
    for n in ("base", "head"):
        o = obs.get(n) or {}
        got = sorted({d["model"] for d in o.get("decodes") or []})
        out.append((f"{n}: three decodes measured", len(got) == 3, ", ".join(got) + " " + str(o.get("errors"))[:600]))
    return out


def table(obs):
    r = ["| state | model | arm | s (4 decodes) | peak above weights MiB | held after MiB | Winograd calls | PSNR mean / worst | counts |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n, o in _s(obs).items():
        for d in o.get("decodes") or []:
            q = f"fp32 {d['psnr_vs_fp32']}" if "psnr_vs_fp32" in d else f"first arm {d.get('psnr_vs_first_arm')}"
            r.append(f"| {n} | {d['model']} | {d['arm']} | {d['s']} | {d['peak_mib']} | {d['held_after_mib']} | {d['winograd_calls']} | {q} | {d['counts']} |")
    r += ["", "| state | x | K, T | dtype | Winograd | finite | rel L2 | worst |", "|---|---|---|---|---|---|---|---|"]
    for n, o in _s(obs).items():
        for k in o.get("kernels") or []:
            r.append(f"| {n} | {k['x']} | {k['k']} | {k['dtype']} | {k['winograd']} | {k['finite']} | {k['rel']:.2e} | {k['worst']:.2e} |")
    return "\n".join(r)


def _bad(o):
    bad = [f"kernel {k['x']} rel {k['rel']:.2e} finite {k['finite']} winograd {k['winograd']}"
           for k in o.get("kernels") or [] if not k["finite"] or not k["rel"] <= 6e-3 or not k["winograd"]]
    return bad + [e[0] + " raised" for e in o.get("errors") or []]


def state_is_fixed(name, o):
    b = _bad(o)
    return not b, "; ".join(b) or "kernels right"


def head_is_worse(base, head):
    bad = _bad(head)
    ref = {d["model"]: d for d in base["decodes"]}
    for d in head["decodes"]:
        b = ref.get(d["model"])
        if not d["finite"]:
            bad.append(d["model"] + " not finite")
        if d["arm"] not in ("shipped", "shipped2") or b is None:
            continue
        if d.get("psnr_vs_fp32") and d["psnr_vs_fp32"][0] < b["psnr_vs_fp32"][0] - 0.7:
            bad.append(f"{d['model']} PSNR {d['psnr_vs_fp32']} vs {b['psnr_vs_fp32']}")
        if not d["winograd_calls"]:
            bad.append(d["model"] + " no Winograd call")
        if d["counts"]["fallback_error"] or d["counts"]["fallback_shape"]:
            bad.append(f"{d['model']} {d['counts']}")
        if d["held_after_mib"][-1] > b["held_after_mib"][-1] + 64:
            bad.append(f"{d['model']} holds {d['held_after_mib']} vs {b['held_after_mib']}")
        if min(d["s"][1:]) > 1.1 * min(b["s"][1:]):
            bad.append(f"{d['model']} slower {d['s']} vs {b['s']}")
    return bool(bad), "; ".join(bad) or "as close to fp32, no slower, no more memory held"
