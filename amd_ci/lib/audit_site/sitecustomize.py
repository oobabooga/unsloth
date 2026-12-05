"""Import-origin audit for AMD CI probes (loaded by `site` because differential.py puts this dir first
on PYTHONPATH). Records, from INSIDE every Python process of a probe run (the probe, a pytest child, a
measurement subprocess), where each watched top-level package was actually imported from, at exit:

  AMD_CI_AUDIT_DIR       where to write <pid>.json
  AMD_CI_AUDIT_PACKAGES  comma separated package names to watch

Then hands over to any sitecustomize this one shadows. Never raises: a failure only means no record,
which differential.py treats as a failed audit (INCONCLUSIVE), not as a clean one.
"""
import os
import sys


def _install():
    out_dir = os.environ.get("AMD_CI_AUDIT_DIR")
    names = [n for n in os.environ.get("AMD_CI_AUDIT_PACKAGES", "").split(",") if n]
    if not out_dir or not names:
        return
    import atexit
    import json

    def _dump():
        origins = {}
        for n in names:
            m = sys.modules.get(n)
            if m is None:
                continue
            f = getattr(m, "__file__", None) or next(iter(getattr(m, "__path__", None) or []), None)
            origins[n] = str(f or "")
        try:
            with open(os.path.join(out_dir, f"{os.getpid()}.json"), "w", encoding = "utf-8") as fh:
                json.dump({"pid": os.getpid(), "argv": sys.argv[:3], "origins": origins}, fh)
        except OSError:
            pass
    atexit.register(_dump)


def _chain():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        from importlib.machinery import PathFinder
        from importlib.util import module_from_spec
        path = [p for p in sys.path if os.path.abspath(p or ".") != here]
        spec = PathFinder.find_spec("sitecustomize", path)
        if spec and spec.loader and os.path.dirname(os.path.abspath(spec.origin or "")) != here:
            mod = module_from_spec(spec)
            spec.loader.exec_module(mod)
    except Exception:  # noqa: BLE001
        pass


try:
    _install()
except Exception:  # noqa: BLE001
    pass
_chain()
