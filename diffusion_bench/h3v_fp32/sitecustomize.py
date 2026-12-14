"""Installs the fp32 H3 attention reference (H3V_FP32_ATTN=1) in the Studio server, then runs the sitecustomize this
one shadows, if any."""
import os
import sys

if not getattr(sys, "_h3v_fp32_site", False):
    sys._h3v_fp32_site = True
    _here = os.path.dirname(os.path.abspath(__file__))
    if os.environ.get("H3V_FP32_ATTN") == "1" and "compile_worker" not in " ".join(sys.argv):
        try:
            if _here not in sys.path:
                sys.path.append(_here)
            import h3v_fp32_attn

            h3v_fp32_attn.install()
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"FP32_ATTN_INSTALL_FAILED {exc!r}\n")
    _seen = False
    for _p in list(sys.path):
        _ap = os.path.abspath(_p or ".")
        if _ap == _here:
            _seen = True
            continue
        _cand = os.path.join(_ap, "sitecustomize.py")
        if _seen and os.path.isfile(_cand):
            with open(_cand) as _fh:
                exec(compile(_fh.read(), _cand, "exec"), {"__name__": "sitecustomize", "__file__": _cand})
            break
