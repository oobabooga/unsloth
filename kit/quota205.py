#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""quota205.py: o1 r205 row 205c (= row 288b): HIP vs Vulkan decode as a function of the host CPU quota. Linux, stdlib only.

  quota205.py calib OUT.json                      CPU-only: the CFS emulator holds a 1-core spinner at each quota (no GPU)
  quota205.py bench CFG.json OUTDIR               per round, per backend: one server; for each quota, set the emulator and run
                                                  the cells (d0 256 tokens, chat 3 x 128, qual: 4 greedy prompts x 192 tokens)
  quota205.py summ OUTDIR | --selftest            verdict (accuracy first)

Why an emulator: the W6800 pod (the only RDNA2 host) is hard-capped at 0.7 core and cannot be raised from inside; AMD CI runners
have no root. CFSEmu reproduces cgroup v2 cpu.max bandwidth control for ONE process tree: every PERIOD (100 ms, the kernel
default) it SIGCONTs the server, sums the CPU time of all its threads (/proc/PID/task/*/schedstat, ns), and SIGSTOPs the whole
process once the period's budget (quota x PERIOD) is used, like CFS throttling a cgroup. If `systemd-run --user --scope -p
CPUQuota=` works on the host, one cross-check point (Q=0.7, both backends) runs under the real kernel quota (cfg "xcheck").

CFG: {"backends": {"hip": {"server": ..., "ld": ..., "argv": [...], "env": {}}, "vk": {...}}, "quotas": [null, 3, 2, 1.5, 1.2,
      1.0, 0.85, 0.7, 0.5], "rounds": 2, "port": 18705, "xcheck": 0.7}
Rows: OUTDIR/rows.jsonl {round, backend, q, cell, n, dec, wall, cpu_s, stopped_s, sha}."""
import glob, hashlib, json, os, signal, statistics, subprocess, sys, threading, time, urllib.request

PERIOD = 0.100
POLL = 0.002
PORT = 18705
QUAL = ["What is 17 times 23? Answer with the number and one sentence of working.",
        "List three differences between TCP and UDP.",
        "Write a haiku about a lighthouse.",
        "A train leaves at 14:35 and arrives at 17:10. How long is the trip?"]


def tree_cpu_ns(pid):
    t = 0
    for p in glob.glob("/proc/%d/task/*/schedstat" % pid):
        try:
            t += int(open(p).read().split()[0])
        except Exception:
            pass
    return t


class CFSEmu(threading.Thread):
    """cpu.max emulation for one process (all threads). q=None: never throttles (still accounts)."""
    def __init__(self, pid):
        super().__init__(daemon=True); self.pid = pid; self.q = None; self.stop_ = False
        self.stopped_s = 0.0; self.periods = 0; self.throttled = 0

    def run(self):
        while not self.stop_:
            t0 = time.monotonic(); c0 = tree_cpu_ns(self.pid); self.periods += 1
            q = self.q
            try:
                os.kill(self.pid, signal.SIGCONT)
            except ProcessLookupError:
                return
            if q is None:
                time.sleep(PERIOD); continue
            budget = q * PERIOD * 1e9; hit = False
            while time.monotonic() - t0 < PERIOD:
                if tree_cpu_ns(self.pid) - c0 >= budget:
                    os.kill(self.pid, signal.SIGSTOP); hit = True; ts = time.monotonic()
                    rest = PERIOD - (ts - t0)
                    if rest > 0:
                        time.sleep(rest)
                    self.stopped_s += time.monotonic() - ts
                    break
                time.sleep(POLL)
            self.throttled += hit
        try:
            os.kill(self.pid, signal.SIGCONT)
        except Exception:
            pass


def calib(out):
    """1-core spinner and a 2-thread spinner (2 processes in one group is not what CFSEmu targets; use 1 process)."""
    res = []
    for q in (0.25, 0.5, 0.7, 0.85):
        p = subprocess.Popen([sys.executable, "-c", "while True: pass"])
        time.sleep(0.3)
        e = CFSEmu(p.pid); e.q = q; e.start()
        c0 = tree_cpu_ns(p.pid); t0 = time.monotonic(); time.sleep(5.0); c1 = tree_cpu_ns(p.pid); t1 = time.monotonic()
        e.stop_ = True; e.join(1); p.kill(); p.wait()
        used = (c1 - c0) / 1e9 / (t1 - t0)
        res.append({"q": q, "used_cores": round(used, 3), "err_pct": round((used / q - 1) * 100, 1), "throttled_periods": e.throttled,
                    "periods": e.periods})
        print(res[-1], flush=True)
    ok = all(abs(r["err_pct"]) <= 8 for r in res)
    json.dump({"rows": res, "pass": ok}, open(out, "w"), indent=1)
    print("CALIB", "PASS" if ok else "FAIL")
    return ok


def chat(msgs, n):
    body = {"messages": msgs, "max_tokens": n, "temperature": 0, "top_k": 1, "seed": 1, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); tf = tl = None; txt = []; usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:") or ln[5:].strip() == "[DONE]":
                continue
            try:
                j = json.loads(ln[5:])
            except Exception:
                continue
            usage = j.get("usage") or usage
            for c in j.get("choices") or []:
                d = c.get("delta") or {}; s = (d.get("reasoning_content") or "") + "\x01" + (d.get("content") or "")
                if s != "\x01":
                    now = time.time(); tf = tf or now; tl = now; txt.append(s)
    n_out = (usage or {}).get("completion_tokens") or len(txt)
    dec = (n_out - 1) / (tl - tf) if tf and tl and tl > tf and n_out > 1 else None
    return {"n": n_out, "dec": dec, "wall": time.time() - t0, "sha": hashlib.sha1("".join(txt).encode()).hexdigest()[:12]}


def ready(proc, s=900):
    t0 = time.time()
    while time.time() - t0 < s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def proc_cpu_s(pid):
    """process CPU time incl. threads that already exited (utime + stime, clock ticks); per-cell accounting"""
    try:
        f = open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()
        return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
    except Exception:
        return 0.0


def measure(emu, pid, cells_out, base, scale=1.0):
    n = lambda k: max(8, int(k * scale))

    def one(cell, fn):
        c0 = proc_cpu_s(pid); s0 = emu.stopped_s; t0 = time.time(); r = fn(); c1 = proc_cpu_s(pid)
        r.update(base, cell=cell, cpu_s=round(c1 - c0, 3), stopped_s=round(emu.stopped_s - s0, 3)); cells_out.append(r)
    one("d0", lambda: chat([{"role": "user", "content": "Write an original story of about 600 words about a lighthouse keeper."}], n(256)))
    msgs = []
    for t, topic in enumerate(("volcanoes", "jazz", "bridge engineering")):
        msgs.append({"role": "user", "content": "Tell me something interesting about %s in a few paragraphs." % topic})
        one("chat", lambda: chat(list(msgs), n(128))); msgs.append({"role": "assistant", "content": "(answer %d)" % t})
    for i, q in enumerate(QUAL):
        one("qual%d" % i, lambda q=q: chat([{"role": "user", "content": q}], n(192)))


LIVE = []   # servers this run started: SIGCONT + kill on any exit, so a killed bench never leaves a SIGSTOPped server behind


def _cleanup(*_):
    for p in LIVE:
        try:
            os.killpg(p.pid, signal.SIGCONT); os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
    if _:
        sys.exit(3)


def port_free(wait_s=60):
    """no listener on PORT (TIME_WAIT leftovers are fine: SO_REUSEADDR, as llama-server binds)"""
    import socket
    t0 = time.time()
    while True:
        s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", PORT)); return True
        except OSError:
            if time.time() - t0 > wait_s:
                return False
            time.sleep(2)
        finally:
            s.close()


def bench(cfgp, od):
    import atexit
    atexit.register(_cleanup); signal.signal(signal.SIGTERM, _cleanup); signal.signal(signal.SIGINT, _cleanup)
    global PORT
    cfg = json.load(open(cfgp)); PORT = cfg.get("port", PORT); os.makedirs(od, exist_ok=True)
    rf = open(os.path.join(od, "rows.jsonl"), "a"); json.dump(cfg, open(os.path.join(od, "cfg_used.json"), "w"), indent=1)
    bks = list(cfg["backends"])
    for r in range(cfg.get("rounds", 2)):
        order = bks if r % 2 == 0 else bks[::-1]
        for b in order:
            B = cfg["backends"][b]; env = dict(os.environ, **B.get("env", {})); env["LD_LIBRARY_PATH"] = B["ld"] + ":" + env.get("LD_LIBRARY_PATH", "")
            lg = open(os.path.join(od, "srv_%s_r%d.log" % (b, r)), "w")
            if not port_free():
                rf.write(json.dumps({"round": r, "backend": b, "status": "no_server", "err": "port %d busy" % PORT}) + "\n"); continue
            p = subprocess.Popen([B["server"]] + B["argv"] + ["--host", "127.0.0.1", "--port", str(PORT)], stdout=lg, stderr=subprocess.STDOUT,
                                 env=env, start_new_session=True)
            LIVE.append(p)
            if not ready(p):
                rf.write(json.dumps({"round": r, "backend": b, "status": "no_server"}) + "\n"); p.kill(); continue
            emu = CFSEmu(p.pid); emu.start()
            chat([{"role": "user", "content": "Say hello."}], 16)   # warm-up, untimed
            qs = cfg["quotas"] if r % 2 == 0 else cfg["quotas"][::-1]
            for q in qs:
                emu.q = q; time.sleep(0.5); out = []
                measure(emu, p.pid, out, {"round": r, "backend": b, "q": q, "method": "emu"}, cfg.get("ntok_scale", 1.0))
                for x in out:
                    rf.write(json.dumps(dict(x, status="ok")) + "\n")
                rf.flush()
            emu.stop_ = True; emu.join(2)
            os.killpg(p.pid, signal.SIGCONT); os.killpg(p.pid, signal.SIGINT)
            try:
                p.wait(60)
            except Exception:
                os.killpg(p.pid, signal.SIGKILL); p.wait()
    xq = cfg.get("xcheck")
    if xq:   # real kernel quota through a transient user scope, if the host allows it
        ok = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "CPUQuota=%d%%" % int(xq * 100), "true"],
                            capture_output=True, timeout=60).returncode == 0
        rf.write(json.dumps({"status": "xcheck_available", "ok": ok}) + "\n")
        if ok:
            for b in bks:
                B = cfg["backends"][b]; env = dict(os.environ, **B.get("env", {})); env["LD_LIBRARY_PATH"] = B["ld"] + ":" + env.get("LD_LIBRARY_PATH", "")
                lg = open(os.path.join(od, "srv_%s_xcheck.log" % b), "w")
                p = subprocess.Popen(["systemd-run", "--user", "--scope", "-q", "-p", "CPUQuota=%d%%" % int(xq * 100), B["server"]] + B["argv"] +
                                     ["--host", "127.0.0.1", "--port", str(PORT)], stdout=lg, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                if ready(p, 1500):
                    emu = CFSEmu(p.pid); emu.start()   # accounting only (q None); the kernel throttles
                    chat([{"role": "user", "content": "Say hello."}], 16); out = []
                    measure(emu, p.pid, out, {"round": 9, "backend": b, "q": xq, "method": "systemd"})
                    for x in out:
                        rf.write(json.dumps(dict(x, status="ok")) + "\n")
                    emu.stop_ = True
                os.killpg(p.pid, signal.SIGINT)
                try:
                    p.wait(60)
                except Exception:
                    os.killpg(p.pid, signal.SIGKILL)
    rf.close(); print("=== QUOTA205 DONE", flush=True)


# ------------------------------------------------------------------ verdict
def summ(rows):
    """Gates: G0 served (every backend x round) -> else VOID; G1 TEXT: per backend, every qual/d0 sha at every quota equals the
    same backend's uncapped sha (a quota must not change greedy output; cross-backend wording may differ) -> else HARNESS_FAIL;
    G2 ENGAGE: the emulator throttled (stopped_s > 0) at the lowest quota for both backends -> else NOT_ENGAGED;
    G3 A/A: uncapped decode spread between rounds <= 3% per backend -> else BADHOST; then the curve: ratio(q) = VK / HIP
    (median of d0 and chat decode over rounds), band = max(2%, 2 x A/A); crossover q* = the largest quota where ratio > 1 + band
    (Vulkan clearly ahead) -> 'prefer Vulkan below q*'. Also the spin check: HIP uncapped cpu_s / wall (cores busy per request)."""
    ok = [r for r in rows if r.get("status") == "ok" and r.get("method", "emu") == "emu"]
    out = {}
    if any(r.get("status") == "no_server" for r in rows) or not ok:
        out["verdict"] = "VOID"; return out
    bks = sorted({r["backend"] for r in ok}); qs = sorted({r["q"] for r in ok}, key=lambda q: 1e9 if q is None else q)
    # G1
    bad = []
    for b in bks:
        ref = {r["cell"]: r["sha"] for r in ok if r["backend"] == b and r["q"] is None and r["cell"] != "chat"}
        bad += [(b, r["q"], r["cell"]) for r in ok if r["backend"] == b and r["cell"] in ref and r["sha"] != ref[r["cell"]]]
    out["g1_diffs"] = bad[:10]
    if bad:
        out["verdict"] = "HARNESS_FAIL"; return out
    lo = min(q for q in qs if q is not None)
    eng = {b: sum(r["stopped_s"] for r in ok if r["backend"] == b and r["q"] == lo) for b in bks}
    out["g2_stopped_s_at_lowest_q"] = {b: round(v, 2) for b, v in eng.items()}
    # a backend that never needs `lo` cores uncapped is legitimately never throttled (Vulkan ~0.3-0.5 core on the W6800)
    busy = {b: statistics.median([r["cpu_s"] / r["wall"] for r in ok if r["backend"] == b and r["q"] is None and r["cell"] == "d0"] or [0])
            for b in bks}
    out["cores_busy_uncapped"] = {b: round(v, 3) for b, v in busy.items()}
    if any(eng[b] <= 0 and busy[b] >= 0.9 * lo for b in bks) or all(eng[b] <= 0 for b in bks):
        out["verdict"] = "NOT_ENGAGED"; return out

    def dec(b, q, rnd=None):
        v = [r["dec"] for r in ok if r["backend"] == b and r["q"] == q and r["cell"] in ("d0", "chat") and r.get("dec")
             and (rnd is None or r["round"] == rnd)]
        return statistics.median(v) if v else None
    rounds = sorted({r["round"] for r in ok})
    aa = {}
    for b in bks:
        v = [dec(b, None, k) for k in rounds]; v = [x for x in v if x]
        aa[b] = (max(v) / min(v) - 1) if len(v) >= 2 else 0.0
    out["aa_pct"] = {b: round(v * 100, 2) for b, v in aa.items()}
    if max(aa.values()) > 0.03:
        out["verdict"] = "BADHOST"; return out
    band = max(0.02, 2 * max(aa.values()))
    curve = {}
    for q in qs:
        h, v = dec("hip", q), dec("vk", q)
        cpu = {b: statistics.median([r["cpu_s"] / max(1, r["n"]) * 1000 for r in ok if r["backend"] == b and r["q"] == q and r["cell"] == "d0"] or [0])
               for b in bks}
        curve["uncapped" if q is None else q] = {"hip": round(h, 2) if h else None, "vk": round(v, 2) if v else None,
                                                 "vk_over_hip": round(v / h, 3) if h and v else None,
                                                 "cpu_ms_per_tok": {b: round(x, 2) for b, x in cpu.items()}}
    out["curve"] = curve; out["band_pct"] = round(band * 100, 2)
    # transfer to another card (e.g. the W6800): the quota-induced loss of each backend relative to its own uncapped speed is the
    # portable part (HIP's sync spin fills the GPU time on any card); predicted VK/HIP(q) = PARITY x vk_rel(q) / hip_rel(q), with
    # PARITY = that card's uncapped VK/HIP (W6800 r11 12-15: d0 0.98, chat 0.97, d16k 1.11 -> default 1.0)
    hu_, vu_ = curve["uncapped"]["hip"], curve["uncapped"]["vk"]
    par = float(os.environ.get("Q205_PARITY", "1.0")); pred = {}
    for q in qs:
        if q is None or not (hu_ and vu_ and curve[q]["hip"] and curve[q]["vk"]):
            continue
        hr, vr = curve[q]["hip"] / hu_, curve[q]["vk"] / vu_
        curve[q].update(hip_rel=round(hr, 3), vk_rel=round(vr, 3)); pred[q] = round(par * vr / hr, 3)
    out["pred_vk_over_hip_other_card"] = {"parity": par, "by_q": pred,
                                          "q_star": max([q for q, v in pred.items() if v > 1 + band], default=None),
                                          "anchor_w6800_q0.7_measured": "g26 1.45-1.47 / q59 1.47-1.49 (outputs/w6800_1221, real 0.7-core cgroup)"}
    hu = [r for r in ok if r["backend"] == "hip" and r["q"] is None and r["cell"] == "d0"]
    out["hip_cores_busy_uncapped"] = round(statistics.median([r["cpu_s"] / r["wall"] for r in hu]), 3) if hu else None
    ahead = [q for q in qs if q is not None and (curve[q]["vk_over_hip"] or 0) > 1 + band]
    out["q_star"] = max(ahead) if ahead else None
    uc = curve["uncapped"]["vk_over_hip"] or 0
    if uc > 1 + band:
        out["verdict"] = "VK_ALWAYS_AHEAD"
    elif out["q_star"] is None:
        out["verdict"] = "NO_CROSSOVER"
    else:
        out["verdict"] = "CROSSOVER"
    return out


def fake(case):
    rows = []
    for k in range(2):
        for b in ("hip", "vk"):
            for q in (None, 2.0, 1.0, 0.7, 0.5):
                eff = 1e9 if q is None else q   # uncapped = unlimited cores
                R = 50.0 * (1 + (0.004 * k if case != "BADHOST" else 0.05 * k))
                d = R * min(1.0, eff / 1.05) if b == "hip" else min(R, eff / 0.006)   # HIP spins ~1.05 cores; VK 6 ms/token
                if case == "VK_ALWAYS" and b == "vk":
                    d = R * 1.2
                for cell in ("d0", "chat", "qual0"):
                    sha = "x" if not (case == "HARNESS" and b == "hip" and q == 0.5 and cell == "qual0") else "y"
                    st = 0.0 if case == "NOT_ENGAGED" else (0.5 if q is not None and q < 1.1 else 0.0)
                    rows.append({"status": "ok", "round": k, "backend": b, "q": q, "cell": cell, "n": 256, "dec": d, "wall": 256 / d,
                                 "cpu_s": (256 / d) * (1.05 if b == "hip" else 0.3), "stopped_s": st, "sha": sha, "method": "emu"})
    if case == "VOID":
        rows.append({"status": "no_server", "round": 1, "backend": "vk"})
    return rows


def selftest():
    exp = {"CROSSOVER": "CROSSOVER", "HARNESS": "HARNESS_FAIL", "NOT_ENGAGED": "NOT_ENGAGED", "BADHOST": "BADHOST", "VOID": "VOID",
           "VK_ALWAYS": "VK_ALWAYS_AHEAD"}
    n = 0
    for c, w in exp.items():
        s = summ(fake(c)); g = s.get("verdict"); n += g == w
        print("%-12s want %-16s got %-16s %s %s" % (c, w, g, "OK" if g == w else "MISMATCH", ("q*=%s" % s.get("q_star")) if g == "CROSSOVER" else ""))
    s = summ(fake("CROSSOVER")); good = s.get("q_star") == 1.0; n += good
    print("q* in the spin model (HIP 1.05 cores): want 1.0 got %s %s" % (s.get("q_star"), "OK" if good else "MISMATCH"))
    print("selftest %d/%d" % (n, len(exp) + 1))
    return n == len(exp) + 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a[0] == "calib":
        sys.exit(0 if calib(a[1]) else 1)
    if a[0] == "bench":
        bench(a[1], a[2])
    elif a[0] == "summ":
        if a[1] == "--selftest":
            sys.exit(0 if selftest() else 1)
        rows = [json.loads(l) for l in open(os.path.join(a[1], "rows.jsonl")) if l.strip()]
        s = summ(rows); s["xcheck"] = [r for r in rows if r.get("method") == "systemd"][:12]
        json.dump(s, open(os.path.join(a[1], "summary205c.json"), "w"), indent=1); print(json.dumps(s, indent=1)); print("VERDICT", s["verdict"])
        sys.exit(0 if s["verdict"] in ("CROSSOVER", "NO_CROSSOVER", "VK_ALWAYS_AHEAD") else 2)
    else:
        sys.exit(__doc__)
