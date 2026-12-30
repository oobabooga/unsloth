"""Writes down every process Studio's server starts, and with RELOAD_SAMPLE where its threads are every 10 ms."""
import json, os, subprocess, sys, threading, time
F = os.environ.get("RELOAD_TRACE")
if F and not any("_probe" in a for a in getattr(sys, "orig_argv", [])[:3]):
    _init, _wait = subprocess.Popen.__init__, subprocess.Popen.wait
    def put(**k):
        with open(F, "a", encoding = "utf-8") as f: f.write(json.dumps({"t": time.time(), "pid": os.getpid(), **k}) + "\n")
    def init(self, args, *a, **k):
        self._t0 = time.time(); self._name = [os.path.basename(str(x))[:60] for x in (args if isinstance(args, (list, tuple)) else [args])][:3]; _init(self, args, *a, **k)
        def ended(p = self):
            while p.returncode is None and p.poll() is None and time.time() - p._t0 < 20: time.sleep(0.01)
            put(ran = p._name, s = round(time.time() - p._t0, 3), start = p._t0)
        threading.Thread(target = ended, daemon = True).start()
    subprocess.Popen.__init__ = init
    def watch_hub():
        """Every request that really leaves for the Hub: method, path without its signature, answer, seconds, the limit's own header. Looked up at each call, so it is seen whenever it is put in."""
        done = set()
        def wrap(m):
            real = m.Client._send_single_request
            def send(self, request):
                t = time.time(); code, limit = None, None
                try: a = real(self, request); code = a.status_code; limit = a.headers.get("ratelimit") or a.headers.get("retry-after"); return a
                except BaseException as e: code = type(e).__name__; raise
                finally:
                    if "huggingface" in str(request.url.host) or "hf.co" in str(request.url.host): put(hub = [request.method, str(request.url).split("?")[0][:200], code, limit], at = t, took = round(time.time() - t, 3))
            m.Client._send_single_request = send
        while time.time() - T_START < 900 and len(done) < 2:
            for n in ("httpx", "httpx2"):
                m = sys.modules.get(n)
                if n not in done and m is not None and hasattr(getattr(m, "Client", None), "_send_single_request"): wrap(m); done.add(n); put(hub_watch = n)
            time.sleep(0.02)
    T_START = time.time(); threading.Thread(target = watch_hub, daemon = True).start()
    if os.environ.get("RELOAD_SAMPLE"):
        def sample():
            me = threading.get_ident(); on = F + ".on"
            while True:
                if not os.path.exists(on): time.sleep(0.05); continue
                n, seen = 0, {}
                while os.path.exists(on):
                    for t, f in sys._current_frames().items():
                        if t == me: continue
                        st = set()
                        while f:
                            c = f.f_code; q = c.co_filename.replace("\\", "/")
                            if "/studio/backend/" in q: st.add(q.split("/studio/backend/")[1] + ":" + c.co_name)
                            f = f.f_back
                        for x in st: seen[x] = seen.get(x, 0) + 1
                    n += 1; time.sleep(0.01)
                put(samples = n, where = sorted(seen.items(), key = lambda v: -v[1])[:70])
        threading.Thread(target = sample, daemon = True).start()
