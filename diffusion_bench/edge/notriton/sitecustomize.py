"""First on a Studio server's PYTHONPATH when the arm sets DBENCH_BLOCK_TRITON=1: hides Triton (import fails,
importlib.util.find_spec returns None) in the server and every Python child it starts, as in a venv without
triton-windows. Then runs the next sitecustomize after this one on sys.path, once (a shim that chains back to this
file finds the guard and stops)."""

import os
import sys

sys.modules["triton"] = None  # type: ignore[assignment]
os.environ.setdefault("DBENCH_TRITON_BLOCKED", "1")

if not getattr(sys, "_dbench_notriton_chained", False):
    sys._dbench_notriton_chained = True
    _here = os.path.dirname(os.path.abspath(__file__))
    _seen = False
    for _p in sys.path:
        _d = os.path.abspath(_p or ".")
        if _d == _here:
            _seen = True
            continue
        _cand = os.path.join(_d, "sitecustomize.py")
        if _seen and os.path.isfile(_cand):
            with open(_cand, encoding = "utf-8") as _fh:
                exec(compile(_fh.read(), _cand, "exec"), {"__name__": "sitecustomize", "__file__": _cand})
            break
