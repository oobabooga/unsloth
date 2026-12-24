"""pytest plugin: the two modules with the edits of variant $VARIANT of slim_variants.py"""
import os, sys, types
name = os.environ.get("VARIANT"); B = os.environ["MUTATE_BACKEND"]; sys.path.insert(0, B)
if name:
    ns = {}; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("VARIANTS", "slim_variants.py"))).read(), ns); edits = ns["V"][name]
    import core.inference
    for f in ("turn_record", "cut_matches"):
        src = open(f"{B}/core/inference/{f}.py", encoding="utf-8").read()
        for g, old, new in edits:
            if g == f: assert src.count(old) == 1, old; src = src.replace(old, new)
        m = types.ModuleType("core.inference." + f); m.__file__ = f"{B}/core/inference/{f}.py"; sys.modules[m.__name__] = m; exec(compile(src, m.__file__, "exec"), m.__dict__); setattr(core.inference, f, m)
