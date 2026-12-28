#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ci_read.py WORK KIT PACKAGE_DIR DEVICE ARM... : row 1180, how many values does NemoChonk read wrong, by the way its picture encoder runs. Public package, public model. ARM: cpu (encoder on the processor), card, card+F32, card+F16"""
import base64, glob, json, os, re, subprocess as sp, sys, time, urllib.request
W, K, PK, DEV = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3]), sys.argv[4]; ARMS = sys.argv[5:]; OUT = W + "/out"; os.makedirs(OUT, exist_ok=True); s = glob.glob(PK + "/**/llama-server", recursive=True)[0]; d = os.path.dirname(s); PORT = 18461; T = json.load(open(K + "/truth.json"))
MOD, PROJ = os.environ["MOD"], os.environ["PROJ"]; EXTRA = os.environ.get("SRV_EXTRA", "").split()
def post(p, b=None, t=1800): return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, p), json.dumps(b).encode() if b else None, {"Content-Type": "application/json"}), timeout=t).read())
Z = {}
for arm in ARMS:
    where, _, acc = arm.partition("+"); e = {k: v for k, v in os.environ.items() if not re.search("TOKEN|SECRET|GGML_|LLAMA_", k)}; e["LD_LIBRARY_PATH"] = d + ":" + e.get("LD_LIBRARY_PATH", "")
    if acc: e.update(LD_PRELOAD=K + "/acc.so", ACC=acc)
    name = re.sub("[^A-Za-z0-9]", "_", DEV + "_" + arm) + ("_again" if re.sub("[^A-Za-z0-9]", "_", DEV + "_" + arm) in Z else ""); log = OUT + "/read_%s.log" % name; p = sp.Popen([s, "-m", MOD, "--mmproj", PROJ, "--host", "127.0.0.1", "--port", str(PORT), "-c", "16384", "--parallel", "1", "-ngl", "-1", "--fit", "off", "--flash-attn", "on", "--jinja", "--verbosity", "4", "--reasoning", "off", *EXTRA, *(["--no-mmproj-offload"] if where == "cpu" else [])], stdout=open(log, "w"), stderr=sp.STDOUT, env=e); t = time.time()
    while True:
        if p.poll() is not None or time.time() - t > 900: print("ARM", name, "server not ready", open(log, errors="replace").read()[-1500:]); break
        try:
            if post("/health", t=3).get("status") == "ok": break
        except Exception: time.sleep(1)
    if p.poll() is not None: continue
    R = {}
    for n, v in T.items():
        im = "data:image/png;base64," + base64.b64encode(open(K + "/pics/" + n, "rb").read()).decode()
        try: j = post("/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": im}}, {"type": "text", "text": v["q"]}]}], "max_tokens": 1100, "temperature": 0, "cache_prompt": False}); a = j["choices"][0]["message"].get("content") or ""
        except Exception as x: a = "FAILED " + (x.read().decode(errors="replace")[:150] if hasattr(x, "read") else repr(x)[:150])
        have = {}
        for w in re.findall(r"[A-Za-z0-9.\-]+", a): have[w] = have.get(w, 0) + 1
        bad = [];
        for row in v["a"]:
            for w in row:
                if have.get(w, 0) > 0: have[w] -= 1
                else: bad.append(w)
        R[n] = {"wrong": len(bad), "of": sum(map(len, v["a"])), "bad": bad[:12], "text": a}
    Z[name] = R; json.dump(Z, open(OUT + "/read_%s.json" % DEV, "w")); L = open(log, errors="replace").read()
    print("ARM %-18s wrong %d of %d | %s | requests changed: %s | %.0f s" % (name, sum(x["wrong"] for x in R.values()), sum(x["of"] for x in R.values()), " ".join("%s %d" % (n[:-4], x["wrong"]) for n, x in R.items()), len(re.findall("^ACC ", L, re.M)), time.time() - t), flush=True); p.terminate(); p.wait(); time.sleep(3)
N = list(Z)
for n in N[1:]: print("SAME ANSWER as %s: %s %d of %d" % (N[0], n, sum(Z[n][q]["text"] == Z[N[0]][q]["text"] for q in T), len(T)))
for n in N: print("FAILED", n, [q for q in T if Z[n][q]["text"].startswith("FAILED")])
print("=== DONE", DEV)
