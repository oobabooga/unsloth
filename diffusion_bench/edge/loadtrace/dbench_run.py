"""R9h diagnostic launcher: python dbench_run.py <studio run.py> args... imports the cold-load tracer, then runs
Studio's run.py as __main__ with its own directory first on sys.path (as `python run.py` would)."""
import os
import runpy
import sys

if __name__ == "__main__":
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, _here)
    import dbench_loadtrace  # noqa: F401,E402
    sys.path.remove(_here)
    target = os.path.abspath(sys.argv[1])
    sys.argv = sys.argv[1:]
    if sys.path and os.path.abspath(sys.path[0] or ".") == _here:
        sys.path[0] = os.path.dirname(target)
    else:
        sys.path.insert(0, os.path.dirname(target))
    runpy.run_path(target, run_name = "__main__")
