# SPDX-License-Identifier: AGPL-3.0-only
"""kvb.py: one user against several slot plans on one host. Stdlib only.
plan.json = {"cells": [{"name", "free_mib" (ballast target, 0 = none), "rounds", "tests", "deep", "arms": [{"name", "bin", "argv", "env", "np"}]}]}
Each round rotates the arm order; every arm is a fresh llama-server; the first 8K prompt is thrown away. One JSON line per request.
  python3 kvb.py --plan plan.json --bins r142=DIR,f4=DIR --out OUT [--cells a,b] [--model-root DIR]
"""
import argparse, atexit, glob, hashlib, http.client, json, os, random, re, signal, socket, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--plan", required=True); ap.add_argument("--bins", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--cells", default=""); ap.add_argument("--rounds", type=int, default=0); ap.add_argument("--lib", default="")
ap.add_argument("--deadline-min", type=float, default=1e9)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = dict(x.split("=", 1) for x in a.bins.split(","))
OUT = os.path.abspath(a.out); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LIVE = set()


def kill_all(*_):
    for p in list(LIVE):
        try:
            os.killpg(p, signal.SIGKILL)
        except Exception:
            pass


atexit.register(kill_all)
for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(s, lambda *_: (kill_all(), os._exit(143)))


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


P = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))["rounds"]


def code_text(seed, n_tok):
    rnd = random.Random(seed); out, chars, i = [], 0, 0
    vocab = "def class return import self value index buffer tensor layer expert cache prompt token decode result config device memory stream kernel batch offset length update check error state queue thread worker file path read write open close parse format string number".split()
    while chars < n_tok * 6:
        i += 1
        l = "    def %s_%s_%d(self, %s, %s):\n        return self.%s(%s) + %d\n" % (rnd.choice(vocab), rnd.choice(vocab), i, rnd.choice(vocab), rnd.choice(vocab), rnd.choice(vocab), rnd.choice(vocab), rnd.randint(0, 9999))
        out.append(l); chars += len(l)
    return "".join(out)


def gpu_used():
    try:
        r = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        if r.returncode == 0:
            return int(r.stdout.split()[0])
    except Exception:
        pass
    v = 0
    for d in glob.glob("/sys/class/drm/card*/device"):
        for f in ("mem_info_vram_used", "mem_info_gtt_used"):
            try:
                v += int(open(os.path.join(d, f)).read()) >> 20
            except Exception:
                pass
    return v


SHA = {}


def sha_of(p):
    s = os.stat(p); k = (p, s.st_ino, s.st_size, s.st_mtime_ns)
    if k not in SHA:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(8 << 20), b""):
                h.update(b)
        SHA[k] = h.hexdigest()
    return SHA[k]


def loaded(pid, d):
    """sha256 of the engine files the RUNNING server has mapped (/proc/PID/maps), not of what the folder holds; any of them from another folder is an error"""
    m = {}
    for l in open("/proc/%d/maps" % pid):
        p = l.split(None, 5)[5].strip() if len(l.split(None, 5)) > 5 else ""
        n = os.path.basename(p)
        if n == "llama-server" or n.startswith(("libllama", "libggml", "libmtmd")):
            m[n] = p
    bad = [p for p in m.values() if os.path.dirname(os.path.realpath(p)) != os.path.realpath(d) and os.path.dirname(p) != os.path.realpath(d)]
    if bad:
        raise RuntimeError("engine files loaded from another folder than %s: %s" % (d, bad))
    r = {n: sha_of(p) for n, p in sorted(m.items())}
    if "llama-server" not in r or not any(n.startswith("libllama.so") for n in r):
        raise RuntimeError("llama-server / libllama.so not in the process maps: %s" % sorted(r))
    return r


class Server:
    def __init__(self, cell, arm, tag):
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        d = BIN[arm["bin"]]; e = dict(os.environ); e.update(arm.get("env") or {})
        e["LD_LIBRARY_PATH"] = ":".join(x for x in (d, a.lib, e.get("LD_LIBRARY_PATH", "")) if x)
        cmd = [os.path.join(d, "llama-server")] + arm["argv"] + ["--port", str(self.port), "--host", "127.0.0.1"]
        self.logp = os.path.join(OUT, cell, tag + ".log"); self.f = open(self.logp, "w")
        self.f.write("ARGV %s\nENV %s\n" % (" ".join(cmd), json.dumps(arm.get("env") or {}))); self.f.flush()
        t = time.time()
        self.p = subprocess.Popen(cmd, stdout=self.f, stderr=subprocess.STDOUT, env=e, start_new_session=True); LIVE.add(self.p.pid)
        while True:
            if self.p.poll() is not None:
                raise RuntimeError("server exited rc=%s: %s" % (self.p.returncode, open(self.logp, errors="replace").read()[-1500:]))
            try:
                if json.loads(self.get("/health", 3)).get("status") == "ok":
                    break
            except Exception:
                pass
            if time.time() - t > 900:
                raise RuntimeError("server not healthy in 900 s")
            time.sleep(0.25)
        self.load_s = time.time() - t
        self.loaded = loaded(self.p.pid, d)
        want = json.load(open(os.path.join(HERE, "ov_sha.json"))).get(re.sub("(hip|vk)$", "", arm["bin"]), {}) if os.path.exists(os.path.join(HERE, "ov_sha.json")) else {}
        wrong = {n: (h[:12], want[n][:12]) for n, h in self.loaded.items() if n in want and want[n] != h}
        if wrong:
            self.stop(); raise RuntimeError("arm %s runs other binaries than %s: %s" % (arm["name"], arm["bin"], wrong))

    def get(self, path, timeout=30):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout); c.request("GET", path); r = c.getresponse().read(); c.close(); return r

    def post(self, path, body, timeout=1800):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"}); r = c.getresponse().read(); c.close(); return json.loads(r)

    def cpu(self):
        try:
            f = open("/proc/%d/stat" % self.p.pid).read().rsplit(")", 1)[1].split(); return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
        except Exception:
            return None

    def stop(self):
        try:
            os.killpg(self.p.pid, signal.SIGTERM); self.p.wait(25)
        except Exception:
            try:
                os.killpg(self.p.pid, signal.SIGKILL)
            except Exception:
                pass
            self.p.wait()
        LIVE.discard(self.p.pid); self.f.close()
        subprocess.run(["gzip", "-f", self.logp])

    def ask(self, ids, n, on_first=None, delay=0.0):
        """one streamed greedy completion; returns the record and the reply's token ids"""
        if delay:
            time.sleep(delay)
        body = {"prompt": ids, "n_predict": n, "temperature": 0.0, "ignore_eos": True, "cache_prompt": True, "stream": True, "return_tokens": True}
        c0 = self.cpu(); t = time.time(); ttft = None; toks = []; tm = {}; err = None; parked = 0; gaps = []; last = None
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1800)
            c.request("POST", "/completion", json.dumps(body), {"Content-Type": "application/json"}); r = c.getresponse()
            if r.status != 200:
                err = "HTTP %d %s" % (r.status, r.read()[:300])
            else:
                for line in r:
                    if line.startswith(b": preempted"):
                        parked += 1
                    if not line.startswith(b"data:"):
                        continue
                    d = json.loads(line[5:]) if line[5:].strip() != b"[DONE]" else {}
                    if "error" in d:
                        err = str(d["error"])[:300]; break
                    if d.get("tokens"):
                        now = time.time()
                        if ttft is None:
                            ttft = now - t
                            if on_first:
                                on_first.set()
                        else:
                            gaps.append(now - last)
                        last = now; toks += d["tokens"]
                    if d.get("stop"):
                        tm = d.get("timings") or {}
            c.close()
        except Exception as ex:
            err = repr(ex)[:300]
        if on_first:
            on_first.set()
        w = time.time() - t; c1 = self.cpu()
        dn, da = tm.get("draft_n") or 0, tm.get("draft_n_accepted") or 0
        pn, pm = tm.get("predicted_n") or 0, tm.get("predicted_ms") or 0
        rec = {"n_in": len(ids), "n": len(toks), "ttft": ttft, "wall": w, "pp_n": tm.get("prompt_n"), "pp_ms": tm.get("prompt_ms"), "cache_n": tm.get("cache_n"),
               "tg": tm.get("predicted_per_second"), "tg_n": pn, "tg_ms": pm, "draft_n": dn, "draft_acc": da,
               "ms_step": pm / max(1, pn - da) if pm else None, "gap_max": max(gaps) if gaps else None, "cpu_s": (c1 - c0) if c0 is not None and c1 is not None else None,
               "md5": hashlib.md5(json.dumps(toks).encode()).hexdigest()[:8], "parked": parked, "err": err}
        return rec, toks


def together(srv, jobs):
    """jobs = [(ids, n, wait_event, delay, first_event)] run at once; returns [(rec, toks)]"""
    out = [None] * len(jobs)

    def go(i):
        ids, n, ev, delay, first = jobs[i]
        if ev:
            ev.wait()
        out[i] = srv.ask(ids, n, on_first=first, delay=delay)
    th = [threading.Thread(target=go, args=(i,)) for i in range(len(jobs))]
    t = time.time(); [x.start() for x in th]; [x.join() for x in th]
    return out, time.time() - t


TOK = {}


def ids_of(srv, key, text, n):
    if key not in TOK:
        TOK[key] = srv.post("/tokenize", {"content": text, "add_special": False})["tokens"]
    x = TOK[key]
    if len(x) < n:
        raise RuntimeError("prompt %s too short: %d < %d" % (key, len(x), n))
    return x[:n]


def run_arm(cell, arm, rnd, emit):
    tag = "%s_r%d" % (arm["name"], rnd)
    srv = Server(cell["name"], arm, tag)
    tests = [t for t in arm.get("tests") or cell["tests"] if t != "deep" or rnd < cell.get("deep_rounds", 99)]; G = cell.get("gen", 128)
    try:
        props = json.loads(srv.get("/props", 60)); n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
        emit({"kind": "launch", "load_s": srv.load_s, "vram_mib": gpu_used(), "n_ctx": n_ctx, "slots": props.get("total_slots"), "preempt": props.get("preempt"), "bin": arm["bin"], "loaded": srv.loaded})
        E = lambda kind, rec, **k: emit(dict(rec, kind=kind, **k))
        m = cell.get("model", cell["name"])
        warm = ids_of(srv, m + ".w", code_text(1, 9000), cell.get("warm", 8192)); srv.ask(warm, 4)
        lim = (n_ctx or 1 << 30)
        nat = [P[i]["d16k"] for i in range(4)]
        turn = lambda i: ids_of(srv, m + ".t", P[3]["pp8k"], 4000)[i * 150:(i + 1) * 150]
        small = lambda i, n: ids_of(srv, m + ".s%d" % i, P[i % 4]["copy"] if i < 4 else P[i % 4]["pp8k"], n)
        if "d0" in tests:
            r, _ = srv.ask(ids_of(srv, m + ".d0", P[0]["story"] + " " + P[2]["pp512"], 64), 192); E("d0", r)
        if "pp8k" in tests:
            r, _ = srv.ask(ids_of(srv, m + ".p8", code_text(8, 9000), 8192), 1); E("pp8k", r)
        if "pp32k" in tests:
            n = min(32768, lim - 1024); r, _ = srv.ask(ids_of(srv, m + ".p32", code_text(32, 34000), n), 1); E("pp32k", r)

        def chat(pre, base, D, second):
            h = list(base); r, t = srv.ask(h, G); E(pre + "_t1", r); h += t
            h += turn(D); r, t = srv.ask(h, G); E(pre + "_t2", r); h += t
            if second:  # a second chat that starts after this one went idle, then back to the first
                r, _ = srv.ask(small(4, 2000), 96); E(pre + "_other", r)
                h += turn(D + 1); r, t = srv.ask(h, G); E(pre + "_back", r); h += t
            ev = threading.Event()  # a second chat that overlaps this one once, then ends
            h += turn(D + 2)
            (x, y), _w = together(srv, [(h, 2 * G + 64, None, 0, ev), (small(1, 1500), 96, ev, 0.2, None)])
            E(pre + "_ov", x[0]); E(pre + "_ov2", y[0]); h += x[1]
            for i in range(cell.get("post", 2)):
                h += turn(D + 3 + i); r, t = srv.ask(h, G); E(pre + "_post%d" % (i + 1), r); h += t
        if "c16" in tests:
            chat("c16", ids_of(srv, m + ".c16", nat[0] + P[0]["pp8k"], 16384), 0, True)
        if "deep" in tests:
            chat("deep", ids_of(srv, m + ".deep", nat[1] + nat[2] + nat[3] + nat[0] + P[1]["pp8k"] + P[2]["pp8k"], min(cell.get("deep", 60000), lim - 5000)), 6, False)
        if "tiny" in tests:
            for n_in, tag2 in ((64, "tiny0"), (16000, "tiny16k")):
                for k in range(3):
                    r, _ = srv.ask(ids_of(srv, m + ".y%d%d" % (n_in, k), code_text(70 + k, n_in + 200), n_in), 1500); E(tag2, r, k=k)
        for N in (2, 4):
            if "mu%d" % N in tests:
                o, w = together(srv, [(small(4 + i, 1000), 192, None, 0, None) for i in range(N)])
                emit({"kind": "mu%d" % N, "wall": w, "agg": sum(x[0]["n"] for x in o) / w, "users": [{k: x[0][k] for k in ("n", "ttft", "wall", "tg", "md5", "err", "parked", "draft_n", "draft_acc")} for x in o]})
        emit({"kind": "end", "vram_mib": gpu_used()})
    finally:
        srv.stop()


BALLAST = r'''
import ctypes, sys, time
t = int(sys.argv[1]) << 20; c = ctypes.CDLL("libcuda.so.1"); ck = lambda r: r == 0 or sys.exit("cuda rc %d" % r)
ck(c.cuInit(0)); d = ctypes.c_int(); ck(c.cuDeviceGet(ctypes.byref(d), 0)); x = ctypes.c_void_p(); ck(c.cuCtxCreate_v2(ctypes.byref(x), 4, d))
f, n = ctypes.c_size_t(), ctypes.c_size_t(); g = lambda: (ck(c.cuMemGetInfo_v2(ctypes.byref(f), ctypes.byref(n))), f.value)[1]
while g() > t + (4 << 20):
    p = ctypes.c_uint64(); s = min(f.value - t, 1 << 30) & ~((2 << 20) - 1)
    if s <= 0: break
    ck(c.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(s)))
print("READY free %d MiB of %d" % (g() >> 20, n.value >> 20), flush=True)
time.sleep(1e6)
'''


def main():
    plan = json.load(open(a.plan)); only = [x for x in a.cells.split(",") if x]
    for cell in plan["cells"]:
        if only and cell["name"] not in only:
            continue
        os.makedirs(os.path.join(OUT, cell["name"]), exist_ok=True)
        res = os.path.join(OUT, cell["name"], "result.jsonl"); bal = None
        if cell.get("free_mib"):
            bal = subprocess.Popen([sys.executable, "-c", BALLAST, str(cell["free_mib"])], stdout=subprocess.PIPE, text=True, start_new_session=True); LIVE.add(bal.pid)
            l = bal.stdout.readline(); log(cell["name"], "ballast", l.strip())
            if "READY" not in l:
                log("BALLAST FAILED"); continue
        arms = cell["arms"]
        for rnd in range(a.rounds or cell.get("rounds", 3)):
            if cell.get("orders"):  # written out: the A/A pair and the parking pair trade places, the optional arms come last
                order = [next(x for x in arms if x["name"] == n) for n in cell["orders"][rnd]]
            else:
                order = [arms[(i + rnd * 2) % len(arms)] for i in range(len(arms))]
                if rnd % 2:
                    order.reverse()
            for arm in order:
                if (time.time() - T0) / 60 > a.deadline_min:
                    log("DEADLINE, stopping"); kill_all(); return

                def emit(rec, arm=arm):
                    rec.update(cell=cell["name"], arm=arm["name"], round=rnd, t=time.time())
                    with open(res, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    if rec["kind"] in ("launch", "end"):
                        log(cell["name"], arm["name"], rnd, rec["kind"], {k: rec.get(k) for k in ("load_s", "vram_mib", "n_ctx", "slots", "preempt") if k in rec}, " ".join("%s=%s" % (n, h[:12]) for n, h in (rec.get("loaded") or {}).items() if n == "llama-server" or n.startswith(("libllama.so", "libllama-server", "libggml-cuda", "libggml-hip", "libggml-vulkan"))))
                    elif rec["kind"].startswith("mu"):
                        log(cell["name"], arm["name"], rnd, rec["kind"], "agg %.1f slowest wall %.1f" % (rec["agg"], max(u["wall"] for u in rec["users"])), [u["err"] for u in rec["users"] if u["err"]])
                    else:
                        log(cell["name"], arm["name"], rnd, rec["kind"], "in %d ttft %.3f pp %.0f tg %.1f step %.2f ms md5 %s cache %s cpu %.2f%s" % (
                            rec["n_in"], rec["ttft"] or -1, 1e3 * (rec["pp_n"] or 0) / (rec["pp_ms"] or 1e9), rec["tg"] or 0, rec["ms_step"] or 0, rec["md5"], rec["cache_n"], rec["cpu_s"] or 0,
                            " ERR " + rec["err"] if rec["err"] else ""))
                try:
                    run_arm(cell, arm, rnd, emit)
                except Exception as ex:
                    emit({"kind": "fail", "err": repr(ex)[:1500], "n_in": 0, "ttft": 0, "pp_n": 0, "pp_ms": 0, "tg": 0, "ms_step": 0, "md5": "", "cache_n": 0, "cpu_s": 0})
        if bal:
            os.killpg(bal.pid, signal.SIGKILL); bal.wait(); LIVE.discard(bal.pid); time.sleep(3)
        log("CELL DONE", cell["name"], "%.1f min since start" % ((time.time() - T0) / 60))


main()
