"""Criteria for probes/rocblas_env_probe.py: an SDK without this card's kernels must not break the bundle."""
TITLE = "Windows ROCm: bundled rocBLAS kernels vs a HIP SDK at HIP_PATH"
MODE = "differential"
NEEDS = ["gpu", "windows", "discrete_gpu"]
AFFECTED = "current+sdk_without"
SAME = ["current+sdk_with", "current+no_sdk", "current+user_value", "older+sdk_with"]


def _st(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _ok(c):
    return bool(c and c.get("answered") and c.get("alive_after") and c.get("on_rocm"))


def gates(obs):
    s = _st(obs)
    out = [("every state probed", all(v.get("_probe_rc") == 0 and len(v.get("cells") or {}) == 7 for v in s.values()), str({n: v.get("_probe_rc") for n, v in s.items()}))]
    out.append(("CPU reference answers", all((v.get("cpu") or {}).get("answered") for v in s.values()), ""))
    out.append(("unaffected setups run on the GPU in every state", all(_ok((v.get("cells") or {}).get(c)) for v in s.values() for c in SAME), ""))
    out.append(("negative control: no usable kernels anywhere kills the server", all((v.get("cells") or {}).get("older+sdk_without", {}).get("rocblas_error") for v in s.values()), ""))
    return out


def table(obs):
    r = ["| state | setup | ROCBLAS_TENSILE_LIBPATH | answered on GPU | exit | rocBLAS error | text |", "|---|---|---|---|---|---|---|"]
    for n, v in _st(obs).items():
        for c, x in list((v.get("cells") or {}).items()) + [("cpu", v.get("cpu") or {})]:
            r.append(f"| {n} | {c} | {x.get('libpath')} | {_ok(x)} | {x.get('exit')} | {x.get('rocblas_error')} | {str(x.get('text'))[:70]!r} |")
    return "\n".join(r)


def base_shows_defect(b):
    c = (b.get("cells") or {}).get(AFFECTED) or {}
    return not _ok(c) and bool(c.get("rocblas_error"))


def head_is_fixed(h):
    c = h.get("cells") or {}
    return _ok(c.get(AFFECTED)) and _ok(c.get("image+sdk_without")) and c[AFFECTED]["text"] == c["current+no_sdk"]["text"]
