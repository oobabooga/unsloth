#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""auto.py WORK : fetches the models and the published package b13656-mix-852f67f, starts it once, then waits until a newer release of unslothai/llama.cpp is public (its public feed, no login) and runs reppkg.py with that package. KNOWN = releases that are already out. The wait costs no measurement and saves the downloads afterwards."""
import concurrent.futures as cf, json, os, re, subprocess, sys, tarfile, time, urllib.request
import fix6 as F
H = os.path.dirname(os.path.abspath(__file__)); W = F.W; m = os.environ["MODELS"]; KNOWN = set(os.environ["KNOWN"].split(",")); PKG = "app-%s-linux-x64-rocm-gfx1151.tar.gz"; REL = "https://github.com/unslothai/llama.cpp/releases"


def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "curl/8.5.0", "Cache-Control": "no-cache"}), timeout=30).read().decode()


def sha(j, n):
    if isinstance(j, dict):
        for k, v in j.items():
            s = v.get("sha256") if k == n and isinstance(v, dict) else sha(v, n)
            if s: return s


[os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m", "bins")]
with cf.ThreadPoolExecutor(5) as e: R = list(e.map(lambda f: F.V.fetch(f[0], F.P(f[1]), f[2]), F.F[:1] + [(F.HF + u + n, n, s) for u, n, s in F.M[m]]))
F.log(R); assert all(x[0] for x in R), "download"
d = os.path.join(W, "bins", "x"); os.path.exists(d + "/llama-server") or tarfile.open(F.P("b.tgz")).extractall(d); F.start({"x": d}, m, "x", 3); assert not F.void, F.void; F.rows.clear(); F.log("READY, waits for the next release"); t0 = time.time(); k = 0; END = float(os.environ["UNTIL"])
while True:
    try:
        T = []
        for u in (REL + ".atom", REL):   # the feed and the page with all public releases, pre-releases too, no drafts
            try: T += re.findall(r"releases/tag/(b13656-mix-[0-9a-f]+)\"", get(u))
            except Exception as x: F.log("list", repr(x)[:120])  # noqa: BLE001
        k += 1; new = [t for t in T if t not in KNOWN]
        if new:
            s = sha(json.loads(get(REL + "/download/%s/llama-prebuilt-sha256.json" % new[0])), PKG % new[0])
            if s and len(s) == 64 and F.V.fetch(REL + "/download/%s/" % new[0] + PKG % new[0], F.P("n.tgz"), s)[0]: break   # the package itself is there
    except Exception as x: F.log("feed", repr(x)[:120])  # noqa: BLE001
    if time.time() > END: F.log("NO NEW RELEASE"); sys.exit(3)
    time.sleep(15)
p = os.path.join(W, "bins", "pin"); tarfile.open(F.P("n.tgz")).extractall(p); v = subprocess.run([p + "/llama-server", "--version"], capture_output=True, text=True, env=dict(os.environ, LD_LIBRARY_PATH=p)); v = (v.stdout + v.stderr)[:300]; F.log("VERSION", v.replace("\n", " ")); q = re.search(r"build 13656, commit ([0-9a-f]+)", v); assert q and not q[1].startswith("761b4fd69"), "wrong version"
F.log("RELEASE", new[0], s, "after %.0f s" % (time.time() - t0))
for f in ("fix6.py", "reppkg.py"): q = open(H + "/" + f).read().replace("@TAG@", new[0]).replace("@SHA@", s); open(H + "/" + f, "w").write(q)
sys.exit(subprocess.call([sys.executable, "-u", H + "/reppkg.py", W], env=dict(os.environ, FILES=m)))
