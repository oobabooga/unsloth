#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""vkmem.py WORK --package ZIP|TAR|DIR --cells CELLS.json [--max-min 30] : what takes the card memory on Vulkan after the load?
Every cell starts one llama-server with GGML_VK_MEMORY_LOGGER=1 (the program's own list of every buffer) and reads beside it what the system says this one process holds
(Linux: /proc/PID/fdinfo, Windows: GPU Process Memory counters). Requests one after another: a short one, 8K, 8K, 8K, 16K, short, 8K, 16K tokens.
PROGRAM = the buffers llama.cpp asked for. SYSTEM = what the process holds. If SYSTEM grows and PROGRAM does not, the driver takes it. Result: WORK/out/SUMMARY.md and one log per cell with a time on every line."""
import argparse, glob, http.client, json, os, re, subprocess, sys, tarfile, threading, time, urllib.request, zipfile
P = argparse.ArgumentParser(); P.add_argument("work"); P.add_argument("--package", required=True); P.add_argument("--cells", required=True); P.add_argument("--model-dir", default=""); P.add_argument("--max-min", type=float, default=30); P.add_argument("--port", type=int, default=18481); a = P.parse_args()
WIN = os.name == "nt"; W = os.path.abspath(a.work); O = W + "/out"; os.makedirs(O, exist_ok=True); T0 = time.time(); S = open(O + "/SUMMARY.md", "a", encoding="utf-8"); M = a.model_dir or W + "/m"


def say(*x):
    s = " ".join(map(str, x)); print(s, flush=True); S.write(s + "\n"); S.flush()


def server():
    d = a.package
    if not os.path.isdir(d):
        d = W + "/bin"
        if not os.path.isdir(d): (zipfile.ZipFile(a.package) if a.package.endswith(".zip") else tarfile.open(a.package)).extractall(d)
    e = "llama-server" + (".exe" if WIN else ""); return next(os.path.join(r, e) for r, _, f in os.walk(d) if e in f)


def fdinfo(pid):
    """MiB of card memory and of shared memory of one process (Linux, amdgpu); every client counted once"""
    c = {}
    for f in glob.glob("/proc/%d/fdinfo/*" % pid):
        try: t = open(f).read()
        except OSError: continue
        if "drm-client-id" not in t: continue
        g = dict(re.findall(r"^(drm-[\w-]+):\s*(\S+)", t, re.M)); u = lambda k: int(g.get(k, 0)) / 1024; c[g["drm-client-id"], g.get("drm-pdev")] = (u("drm-total-vram") or u("drm-memory-vram"), u("drm-total-gtt") or u("drm-memory-gtt"))
    return [sum(v[i] for v in c.values()) for i in (0, 1)]


class Sys:
    """samples of the system's own number, (time, card MiB, shared MiB)"""
    def __init__(self, p, name):
        self.v = []; self.p = p; self.stop = False; self.tp = None
        if WIN: self.tp = subprocess.Popen(["typeperf", "-si", "1", r"\GPU Process Memory(pid_%d_*)\Dedicated Usage" % p.pid, r"\GPU Process Memory(pid_%d_*)\Shared Usage" % p.pid, r"\GPU Adapter Memory(*)\Dedicated Usage"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace")
        threading.Thread(target=self.win if WIN else self.lin, daemon=True).start()
    def lin(self):
        while not self.stop and self.p.poll() is None: self.v.append((time.time(), *fdinfo(self.p.pid))); time.sleep(0.25)
    def win(self):
        h = None
        for l in self.tp.stdout:
            c = [x.strip('"') for x in l.strip().split('","')]
            if "Usage" in l: h = c; continue
            if h is None or len(c) != len(h): continue
            f = lambda i: float(c[i]) / 2**20 if re.fullmatch(r"[\d.]+", c[i]) else 0
            d = sum(f(i) for i in range(1, len(h)) if "Process" in h[i] and "Dedicated" in h[i]); s = sum(f(i) for i in range(1, len(h)) if "Shared" in h[i]); self.v.append((time.time(), d or max(f(i) for i in range(1, len(h)) if "Adapter" in h[i]), s))
    def at(self, t0, t1):
        q = [x for x in self.v if t0 <= x[0] <= t1] or self.v[-1:] or [(0, 0, 0)]; return max(x[1] for x in q), max(x[2] for x in q)
    def end(self):
        self.stop = True; self.tp and self.tp.terminate()


def text(n, s): return "Read these notes and name the three most important points.\n" + "\n".join("Note %d: the depot at mile %d reported %d crates, %d late trucks and the weather code %d." % (i + 1, (i * 37 + s * 11) % 997, (i * 53 + s * 7) % 811, (i * 5 + s) % 13, (i * 91 + s * 3) % 463) for i in range(n))


def ask(t, n):
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=600); c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": t}], "max_tokens": n, "temperature": 0, "top_k": 1, "cache_prompt": False}), {"Content-Type": "application/json"}); r = c.getresponse(); j = json.loads(r.read())
    if r.status != 200: raise RuntimeError(str(j)[:300])
    g = j["timings"]; return g["prompt_n"], g["prompt_per_second"], g["predicted_per_second"]


GB = {"B": 2**-20, "KiB": 2**-10, "MiB": 1, "GiB": 1024}
def run(srv, name, c):
    lp = "%s/%s.log" % (O, name); e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}; e.update(GGML_VK_MEMORY_LOGGER="1", **c.get("env", {})); b = os.path.dirname(srv)
    if WIN: e["PATH"] = b + os.pathsep + e.get("PATH", "")
    else: e["LD_LIBRARY_PATH"] = b
    p = subprocess.Popen([srv, "-m", os.path.join(M, *c["model"].split("/"))] + [x.replace("@M", M) for x in c["args"]] + ["--host", "127.0.0.1", "--port", str(a.port)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=e, cwd=b, text=True, errors="replace"); ev, pre = [], []; y = Sys(p, name)
    def rd():
        with open(lp, "w", encoding="utf-8") as f:
            for l in p.stdout:
                t = time.time(); f.write("%.3f %s" % (t - T0, l)); m = re.search(r"ggml_vulkan memory: .*?: ([+-])([\d.]+) ?(\w+) (device|host) .*Total device: ([\d.]+) ?(\w+), total host: ([\d.]+) ?(\w+)", l)
                if m: ev.append((t, m[1], float(m[2]) * GB.get(m[3], 0), m[4], float(m[5]) * GB.get(m[6], 0), float(m[7]) * GB.get(m[8], 0)))
                m = re.search(r"ggml_vk_preallocate_buffers\((\w+): (\w+)\)", l)
                if m: pre.append((t, m[1], m[2]))
    th = threading.Thread(target=rd, daemon=True); th.start(); t = time.time(); rows = []
    say("\n## %s\n`%s` env %s" % (name, " ".join(c["args"]), c.get("env", {}))); say("| after | tokens, tokens/s | PROGRAM card MiB (host) | SYSTEM card MiB (shared) | new scratch buffers |\n|---|---|---|---|---|")
    def row(n, t0, x=""):
        time.sleep(1.3 if WIN else 0.4); t1 = time.time(); q = [v for v in ev if v[0] <= t1]; d = max([v[4] for v in q if v[0] >= t0] or [q[-1][4] if q else 0]); h = q[-1][5] if q else 0; s = y.at(t0, t1); z = ["%s %.0f MiB" % (k, int(v) / 2**20) if v.isdigit() else k for u, k, v in pre if t0 <= u <= t1 and v != "0"]; rows.append((n, d, s[0])); say("| %s | %s | %.0f (%.0f) | %.0f (%.0f) | %s |" % (n, x, d, h, s[0], s[1], ", ".join(z)[:400]))
    try:
        while time.time() - t < 600:
            if p.poll() is not None: raise RuntimeError("server ended while loading")
            try:
                if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % a.port, timeout=3)).get("status") == "ok": break
            except Exception: time.sleep(0.4)  # noqa: BLE001
        row("load", t)
        for i, (n, k) in enumerate(c.get("seq") or [(0, 64), (290, 2), (290, 2), (290, 2), (560, 128), (0, 128), (290, 2), (560, 128)]):
            t1 = time.time(); r = ask(text(n, i) if n else "Explain how a hash table finds a value.", k); row("%d" % (i + 1), t1, "%d at %.0f, writing %.0f" % r)
    except Exception as x: say("ERROR", repr(x)[:300])  # noqa: BLE001
    y.end(); p.poll() is None and p.terminate()
    try: p.wait(90)
    except subprocess.TimeoutExpired: p.kill()
    th.join(20)
    if len(rows) > 2: say("%s: after the load PROGRAM grew %.0f MiB, SYSTEM grew %.0f MiB; the driver's own share %.0f MiB" % (name, max(r[1] for r in rows) - rows[0][1], max(r[2] for r in rows) - rows[0][2], (max(r[2] for r in rows) - rows[0][2]) - (max(r[1] for r in rows) - rows[0][1])))
    big = sorted([v for v in ev if v[1] == "+" and v[3] == "device"], key=lambda v: -v[2])[:8]; say("largest single buffers: " + ", ".join("%.0f MiB at %.1f s" % (v[2], v[0] - t) for v in big)); json.dump({"events": ev, "scratch": pre, "system": y.v, "rows": rows}, open("%s/%s.json" % (O, name), "w")); time.sleep(3)


srv = server(); say("package", os.path.basename(a.package))
for n, c in json.load(open(a.cells, encoding="utf-8")).items():
    if time.time() - T0 > a.max_min * 60: say("time is up, left out:", n); continue
    run(srv, n, c)
