"""python wrap.py studio -p PORT: `unsloth studio` plus a small server in the same process that runs a tool as a chat does. OOM_PORT is its port."""
import http.server, json, os, sys, threading, time


def tools():
    while True:
        for n, m in list(sys.modules.items()):
            if n.endswith("inference.tools") and hasattr(m, "execute_tool"): return m
        time.sleep(.3)


def bench(t, n):
    """Starts with and without the mark, one after the other in turn."""
    cap = t._cap_tool_memory; r = {}
    for name, cmd in (("terminal", {"command": "cat /proc/self/oom_score_adj"}), ("python", {"code": "print(open('/proc/self/oom_score_adj').read())"})):
        for busy in (False, True):
            stop = threading.Event()
            if busy:
                def spin(stop):
                    while not stop.is_set(): sum(range(2000))
                spins = [threading.Thread(target=spin, args=(stop,), daemon=True) for _ in range(3)]
                for x in spins: x.start()
            s = {"off": [], "on": []}; seen = {"off": {}, "on": {}}
            for i in range((20 if busy else n) * 2):
                k = ("off", "on")[i % 2]
                t._cap_tool_memory = cap if k == "on" else (lambda proc, pgid, sandboxed: setattr(proc, "_unsloth_oom_kills", t._oom_kills()))
                a = time.perf_counter(); o = t.execute_tool(name, cmd, session_id="oomtest", timeout=60); s[k].append((time.perf_counter() - a) * 1000)
                o = o.strip()[:40]; seen[k][o] = seen[k].get(o, 0) + 1
            stop.set()
            if busy: [x.join() for x in spins]
            r[f"{name}{' busy' if busy else ''}"] = {k: {"median_ms": round(sorted(v)[len(v) // 2], 2), "p90_ms": round(sorted(v)[int(len(v) * .9)], 2), "seen": seen[k]} for k, v in s.items()}
    t._cap_tool_memory = cap
    # how long a program runs before it has the mark
    code = "import time\na = time.time()\nwhile time.time() - a < 5:\n    if open('/proc/self/oom_score_adj').read().strip() == '1000': break\n    time.sleep(.0005)\nprint(round((time.time() - a) * 1000))"
    for busy in (False, True):
        stop = threading.Event(); spins = [threading.Thread(target=lambda s: [sum(range(2000)) for _ in iter(s.is_set, True)], args=(stop,), daemon=True) for _ in range(3 if busy else 0)]
        for x in spins: x.start()
        v = sorted(int(t.execute_tool("python", {"code": code}, session_id="oomtest", timeout=60).strip() or -1) for _ in range(20 if busy else 100))
        stop.set(); [x.join() for x in spins]; r["ms without the mark" + (" busy" if busy else "")] = {"median": v[len(v) // 2], "largest": v[-1]}
    for mode in ("required",):
        for name, cmd in (("terminal", {"command": "cat /proc/self/oom_score_adj; (cat /proc/self/oom_score_adj)"}),):
            c = {}
            for _ in range(20):
                try: o = t.execute_tool(name, cmd, session_id="oomtest", timeout=60, tool_execution_mode=mode).strip()[:200]
                except Exception as e: o = repr(e)[:200]
                c[o] = c.get(o, 0) + 1
            r[f"{name} {mode}"] = c
    c = {}
    for _ in range(20):
        try: o = t.execute_tool("terminal", {"command": "cat /proc/self/oom_score_adj"}, session_id="oomtest", timeout=60, disable_sandbox=True).strip()[:200]
        except Exception as e: o = repr(e)[:200]
        c[o] = c.get(o, 0) + 1
    r["terminal full access"] = c
    return r


def marks(t, mode):
    """What a program and one that it starts read 0.4 s after the start."""
    r = {}
    for n, name, cmd, k in (("terminal", "terminal", {"command": "sleep .4; read a < /proc/self/oom_score_adj; echo $a; sh -c 'read a < /proc/self/oom_score_adj; echo $a'"}, {"tool_execution_mode": mode}),
                            ("python", "python", {"code": "import time, subprocess\ntime.sleep(.4)\nprint(open('/proc/self/oom_score_adj').read().strip(), flush=True)\nsubprocess.run(['cat', '/proc/self/oom_score_adj'])"}, {"tool_execution_mode": mode}),
                            ("terminal full access", "terminal", {"command": "sleep .4; cat /proc/self/oom_score_adj"}, {"disable_sandbox": True})):
        c = {}
        for _ in range(60):
            o = " ".join(t.execute_tool(name, cmd, session_id="oomtest", timeout=60, **k).split())[:120]; c[o] = c.get(o, 0) + 1
        r[n] = c
    return r


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); t = tools()
        try: o = bench(t, b["bench"]) if "bench" in b else marks(t, b["marks"]) if "marks" in b else t.execute_tool(b["name"], b["args"], session_id="oomtest", timeout=90, tool_execution_mode=b.get("mode", "auto"))
        except BaseException as e: o = "RAISED " + repr(e)
        rec = getattr(t, "_last_tool_execution_record", None); o = json.dumps({"out": o, "backend": rec.as_dict().get("backend") if rec else None}).encode(); self.send_response(200); self.send_header("Content-Length", str(len(o))); self.end_headers(); self.wfile.write(o)


if __name__ == "__main__":
    threading.Thread(target=http.server.ThreadingHTTPServer(("127.0.0.1", int(os.environ["OOM_PORT"])), H).serve_forever, daemon=True).start()
    sys.path.pop(0); sys.argv[0] = "unsloth"
    from unsloth_cli import app
    app()
