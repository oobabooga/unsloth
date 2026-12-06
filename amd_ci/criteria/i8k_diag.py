"""Diagnostic criteria for the gfx1151 W8A8 microbench (probes/i8k_probe.py): records, never judges a fix.
Gates: each state's main run imported its own checkout, ran on ROCm gfx1151 with the RDNA kernels prepared, and
measured every shape. head_is_worse is always False: the run is informational (DIAGNOSTIC)."""

TITLE = "gfx1151 W8A8 vs bf16 per-shape microbench (FLUX.3 klein, Qwen-Image-2.1)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu"]


def _main(o):
    return ((o or {}).get("runs") or {}).get("main") or {}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        r = _main(o)
        ck = str(o.get("checkout", "")).replace("\\", "/").lower()
        mf = str(r.get("module_file", "")).replace("\\", "/").lower()
        ok = (str(r.get("arch", "")).startswith("gfx1151") and bool(r.get("hip")) and r.get("prepare") is True
              and bool(r.get("done")) and bool(ck) and mf.startswith(ck))
        out.append((f"{name}: microbench ran on ROCm gfx1151 with the RDNA kernels, from its own checkout", ok,
                    f"arch {r.get('arch')} hip {r.get('hip')} prepare {r.get('prepare')} done {r.get('done')} "
                    f"module {r.get('module_file')} rc {r.get('rc')} errors {str(r.get('errors'))[:300]}"))
    return out


def head_is_worse(base, head):
    return False, "diagnostic microbench: numbers in the artifact (i8k_*.json)"


def table(obs):
    rows = ["| state | mode | rc | rotq rows | gemm rows | elapsed s |", "|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        for mode, r in (((obs.get(st) or {}).get("runs")) or {}).items():
            rows.append(f"| {st} | {mode} | {r.get('rc')} | {len(r.get('rotq', []))} | {len(r.get('gemm', []))} | "
                        f"{r.get('elapsed_s')} |")
    return "\n".join(rows)
