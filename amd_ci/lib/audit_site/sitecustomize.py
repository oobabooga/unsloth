"""Import-origin audit for AMD CI probes (loaded by `site` because differential.py puts this dir first
on PYTHONPATH, and exports it as AMD_CI_AUDIT_SITE for launchers that rebuild PYTHONPATH). Records, from
INSIDE every Python process of a probe run, where each watched top-level package was imported from:

  AMD_CI_AUDIT_DIR       where to write <pid>.json
  AMD_CI_AUDIT_PACKAGES  comma separated package names to watch

The record is written at startup, again AT EACH watched import (before the import returns, so a process
leaving by os._exit or a forked worker that never runs atexit still leaves its evidence), in a forked
child at fork time, and at exit. Then hands over to the sitecustomize this one shadows (later on
sys.path only). Never raises: a missing record makes differential.py call the run INCONCLUSIVE.
"""
import os
import sys


def _install():
    out_dir = os.environ.get("AMD_CI_AUDIT_DIR")
    names = [n for n in os.environ.get("AMD_CI_AUDIT_PACKAGES", "").split(",") if n]
    if not out_dir or not names or getattr(sys, "_amd_ci_audit_installed", False):
        return
    sys._amd_ci_audit_installed = True
    import json
    watched = set(names)

    def _origin(m):
        f = getattr(m, "__file__", None) or next(iter(getattr(m, "__path__", None) or []), None)
        return str(f or "")

    # Every origin each package ever had in this process: importing the head, measuring, then restoring
    # the base must still show the head import, not only the final one.
    history = {}

    def _write():
        for n in names:
            m = sys.modules.get(n)
            if m is not None:
                history.setdefault(n, set()).add(_origin(m))
        origins = {n: sorted(v) for n, v in history.items()}
        path = os.path.join(out_dir, f"{os.getpid()}.json")
        tmp = f"{path}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w", encoding = "utf-8") as fh:
                json.dump({"pid": os.getpid(), "argv": sys.argv[:3], "origins": origins}, fh)
            os.replace(tmp, path)
        except OSError:
            pass

    from importlib import _bootstrap
    original = _bootstrap._find_and_load

    def _audited(name, import_):
        module = original(name, import_)
        if name in watched:
            history.setdefault(name, set()).add(_origin(module))
            _write()
        return module
    _bootstrap._find_and_load = _audited
    _write()
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child = _write)
    import atexit
    atexit.register(_write)


def _chain():
    """Run the sitecustomize this one shadows: the first one on a sys.path entry AFTER this dir."""
    here = os.path.dirname(os.path.abspath(__file__))
    passed = False
    try:
        import importlib.util
        for entry in list(sys.path):
            if os.path.abspath(entry or os.getcwd()) == here:
                passed = True
                continue
            if not passed:
                continue
            cand = os.path.join(entry or os.getcwd(), "sitecustomize.py")
            if os.path.isfile(cand):
                spec = importlib.util.spec_from_file_location("_amd_ci_audit_chained_sitecustomize", cand)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return
    except Exception:  # noqa: BLE001
        pass


try:
    _install()
except Exception:  # noqa: BLE001
    pass
_chain()
