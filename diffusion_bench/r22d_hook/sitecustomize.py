# Studio server started with R22D_STACKS=FILE: every thread's Python stack every 10 ms, until 60 s after the first picture ends or 240 s; no product code changes.
import os, sys
_here = os.path.dirname(os.path.abspath(__file__))
for _p in sys.path:
    _f = os.path.join(_p or ".", "sitecustomize.py")
    if os.path.isfile(_f) and os.path.dirname(os.path.abspath(_f)) != _here:
        exec(compile(open(_f, encoding="utf-8").read(), _f, "exec"), {"__name__": "sitecustomize_next", "__file__": _f})
        break


def _sampler(path):
    import threading, time
    idle = ("threading.py", "queue.py", "selectors.py", "thread.py", "windows_events.py", "socket.py", "subprocess.py")
    short = lambda c: "/".join(c.co_filename.replace("\\", "/").rsplit("/", 2)[-2:]) + ":" + c.co_name

    def loop():
        me, end = threading.get_ident(), time.time() + 240
        with open(path, "w", encoding="utf-8", buffering=1 << 20) as h:
            last = {}
            while time.time() < end:
                time.sleep(0.01)
                now, names = time.time(), {t.ident: t.name for t in list(threading.enumerate())}
                for i, f in list(sys._current_frames().items()):
                    if i == me: continue
                    k = []
                    while f is not None and len(k) < 70: k.append((f.f_code, f.f_lineno)); f = f.f_back
                    if not k or (k[0][0].co_filename.replace("\\", "/").rsplit("/", 1)[-1] in idle and len(k) < 9): continue
                    if last.get(i) == k: h.write(f"{now:.3f} {i} =\n"); continue
                    last[i] = k
                    h.write(f"{now:.3f} {i} {names.get(i, '?').replace(' ', '_')} | " + " < ".join(f"{short(c)}:{l}" for c, l in k) + "\n")
                if int(now * 100) % 50 == 0: h.flush()
    threading.Thread(target=loop, daemon=True, name="r22d-sampler").start()


if os.environ.get("R22D_STACKS") and "run.py" in " ".join(getattr(sys, "orig_argv", [])) and "--port" in " ".join(getattr(sys, "orig_argv", [])):
    _sampler(os.environ["R22D_STACKS"])
