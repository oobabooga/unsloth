"""The job stops itself before GitHub does: 15 minutes before the limit everything is written and can be uploaded."""
import os, signal, subprocess, time
from pathlib import Path


def stop_at(state, job_min=230, spare_min=15):
    """When this side has to be through. The base side may use half of what is left, the head side the rest."""
    work = Path(os.environ.get("AMD_CI_WORK", ".")); first = work / "out" / "host_pre.json"  # written in the job's first minute
    begin = first.stat().st_mtime if first.exists() else time.time(); end = begin + (job_min - spare_min) * 60; now = time.time()
    return now + (end - now) / 2 if state == "base" else end


def run(cmd, end, env=None):
    """subprocess.run with one output, but the whole process group is ended when the time is up. rc 0 then: the rows written so far count."""
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try: out, _ = p.communicate(timeout=max(1.0, end - time.time())); return subprocess.CompletedProcess(cmd, p.returncode, out)
    except subprocess.TimeoutExpired:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try: os.killpg(p.pid, sig)
            except ProcessLookupError: break
            time.sleep(8 if sig == signal.SIGTERM else 0)
        try: out, _ = p.communicate(timeout=30)
        except subprocess.TimeoutExpired: out = ""
        return subprocess.CompletedProcess(cmd, 0, (out or "") + "\nBUDGET reached, stopped by the job itself before its limit\n")
