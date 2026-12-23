"""A run that should compile its kernels must be seen to do so, otherwise the job stops as VOID."""
import os


def kernels(home):
    """Compiled kernels a run left in its own cache folders."""
    return {d: sum(len(f) for _, _, f in os.walk(home / d)) for d in ("triton", "inductor", "comgr")}


def void(r, before, after, least):
    """Why a first run does not count: it found kernels, or it built (almost) none. None if it is a real first run."""
    if any(before.values()):
        return f"{r['tag']}: cache folders not empty before the run {before}"
    if r.get("rc") != 0:   # a crash or an error is a result, however early it came
        return None
    if after["triton"] + after["inductor"] < least:
        return f"{r['tag']}: only {after} compiled files, at least {least} expected"
    med = sorted((r.get("step_s") or [])[1:])
    if least > 1 and (not med or med[len(med) // 2] < 1.5):
        return f"{r['tag']}: median step {med[len(med) // 2] if med else None} s, too fast for a run that compiles every length"
    return None
