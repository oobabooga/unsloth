"""The job stops itself before GitHub does: 15 minutes before the limit everything is written and can be uploaded."""
import json, os, re, signal, subprocess, tempfile, time
from pathlib import Path


def stop_at(state, job_min=230, spare_min=15):
    """When this side has to be through. The base side may use half of what is left, the head side the rest."""
    work = Path(os.environ.get("AMD_CI_WORK", ".")); first = work / "out" / "host_pre.json"  # written in the job's first minute
    begin = first.stat().st_mtime if first.exists() else time.time(); end = begin + (job_min - spare_min) * 60; now = time.time()
    return now + (end - now) / 2 if state == "base" else end


def run(cmd, end, env=None):
    """subprocess.run with one output, but the whole process group is ended when the time is up. rc 0 then: the rows written so far count.
    The output goes to a file: a stuck child that holds the pipe must not keep us waiting for its end."""
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as log:
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, text=True, start_new_session=True); late = False
        try: p.wait(timeout=max(1.0, end - time.time()))
        except subprocess.TimeoutExpired: late = True
        if late or p.returncode:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try: os.killpg(p.pid, sig)
                except (ProcessLookupError, PermissionError): break
                time.sleep(8 if sig == signal.SIGTERM else 0)
            for f in Path((env or {}).get("EVAL_STUDIO_HOME") or "/nowhere").glob("llama-server.pid"):  # its server runs in a group of its own
                try:
                    pid = int(re.findall(r"\d+", f.read_text())[0])
                    if b"llama-server" in Path(f"/proc/{pid}/cmdline").read_bytes(): os.kill(pid, signal.SIGKILL)
                except (OSError, IndexError): pass
        log.seek(0); out = log.read()
    return subprocess.CompletedProcess(cmd, 0 if late else p.returncode, out + ("\nBUDGET reached, stopped by the job itself before its limit\n" if late else ""))


def run_chats(cmd, end, new_env, rows_file):
    """run(), and again for the rest when one chat hung: that chat gets a row with the error, the others are not lost."""
    out, now = "", Path(str(rows_file) + ".now")
    for _ in range(5):
        now.unlink(missing_ok=True); p = run(cmd, end, new_env()); out += p.stdout
        if p.returncode in (0, 7) or not now.exists() or time.time() > end - 60: break
        key = json.loads(now.read_text()); now.unlink(); print("FLAGS HANG", key, flush=True); print(p.stdout[-6000:], flush=True); out += f"\nFLAGS HANG {json.dumps(key)}\n"
        with open(rows_file, "a", encoding="utf-8") as f: f.write(json.dumps(dict(key, correct=0, err="HANG: the chat did not end", timeout=True, empty=True, leak=[], tokens=[0, 0, 0, 0], reads=[], requests=0, calls=0, rounds=0, resets=0, answer="", sent=[], call_args=[], prompts=[], tools=[], fits=[], ever=0, final=0, lost=0, stack=p.stdout[-9000:])) + "\n")
    p.stdout = out; return p
