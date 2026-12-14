"""H3V_FP32_ATTN=1: installs the fp32 H3 attention reference once diffusers is imported (never imports torch itself,
never writes to stdout), then runs the sitecustomize this one shadows, if any."""
import os
import sys

if not getattr(sys, "_h3v_fp32_site", False):
    sys._h3v_fp32_site = True
    _here = os.path.dirname(os.path.abspath(__file__))
    if os.environ.get("H3V_FP32_ATTN") == "1":
        import importlib.abc
        import importlib.machinery

        class _After(importlib.abc.MetaPathFinder):
            done = False

            def find_spec(self, name, path, target = None):
                if name != "diffusers" or _After.done:
                    return None
                spec = importlib.machinery.PathFinder.find_spec(name, path)
                if spec is None or spec.loader is None:
                    return None
                orig = spec.loader.exec_module

                def exec_module(module):
                    orig(module)
                    if not _After.done:
                        _After.done = True
                        try:
                            if _here not in sys.path:
                                sys.path.append(_here)
                            import h3v_fp32_attn

                            h3v_fp32_attn.install()
                        except Exception as exc:  # noqa: BLE001
                            sys.stderr.write(f"FP32_ATTN_INSTALL_FAILED {exc!r}\n")

                spec.loader.exec_module = exec_module
                return spec

        sys.meta_path.insert(0, _After())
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
