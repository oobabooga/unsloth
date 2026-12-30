#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""kr.py PKG MODELS OUT PLAN(r97|strix|winstrix) PART... : one optional switch of a published llama.cpp package, LLAMA_KV_RANGE. PART = speed:MODEL | park:MODEL | acc:MODEL | judge. Limits: LIMITS.txt"""
import array, atexit, collections, concurrent.futures as cf, glob, hashlib, json, os, platform, re, shutil, statistics as st, struct, subprocess, sys, threading, time, urllib.request
P, MD, O, PL = sys.argv[1:5]; H = os.path.dirname(os.path.abspath(__file__)); os.makedirs(O, exist_ok=True); PORT = 18474; T = open(H + "/wiki.test.raw", encoding="utf-8").read(); C = json.load(open(H + "/c.json"))["plans"]; SW = "LLAMA_KV_RANGE"; Z = float(os.environ.get("KR_SMALL", "1")); END = time.time() + float(os.environ.get("KR_LIMIT_S", "5400"))
BASE = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_", "HF_", "HUGGING"))}; med = st.median
UMA = PL != "r97"; WIN = os.name == "nt"; EXE = P + ("\\llama-server.exe" if WIN else "/llama-server"); BASE["PATH" if WIN else "LD_LIBRARY_PATH"] = P + (os.pathsep + BASE.get("PATH", "") if WIN else "")
if WIN:   # dedicated + shared graphics memory of all processes, once a second
    TOT = 114507; F = [TOT]; PS = "while ($true) { $d = 0; try { foreach ($x in @(Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory -ErrorAction Stop)) { $d += [double]$x.DedicatedUsage + [double]$x.SharedUsage }; [Console]::Out.WriteLine([int]($d/1MB)) } catch { [Console]::Out.WriteLine(-1) }; Start-Sleep -Milliseconds 700 }"
    def samp():
        q = subprocess.Popen(["powershell", "-NoProfile", "-Command", PS], stdout=subprocess.PIPE, text=True); atexit.register(q.kill)
        for l in q.stdout:
            if l.strip().isdigit(): F.append(TOT - int(l))
else:
    rd = lambda f: int(open(f).read()); VT = max(glob.glob(os.environ.get("KR_SYS", "/sys/class/drm/card*/device") + "/mem_info_vram_total"), key=rd)
    KEYS = [VT.replace("total", "used")] + ([VT.replace("vram_total", "gtt_used")] if UMA else []); TOT = sum(rd(k.replace("used", "total")) for k in KEYS) >> 20; F = [TOT]
    def samp():
        while True: F.append(TOT - (sum(map(rd, KEYS)) >> 20)); time.sleep(.02)
threading.Thread(target=samp, daemon=True).start(); time.sleep(6 if WIN else .1)
FILES = {"g26": ("g26/", {}), "q59": ("q59/", {"mmproj-BF16.gguf": "mmproj-BF16.gguf"})}
def http(p, d=None, t=1800): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/%s" % (PORT, p), json.dumps(d).encode() if d else None, {"Content-Type": "application/json"}), timeout=t))
def ask(msgs, n, slot):
    j = http("v1/chat/completions", dict(messages=msgs, max_tokens=max(1, int(n * Z)), temperature=0, seed=1, cache_prompt=True, id_slot=slot)); m = j["choices"][0]["message"]; return (m.get("reasoning_content") or "") + (m.get("content") or ""), j["timings"]
U = lambda x: dict(role="user", content=x); A = lambda x: dict(role="assistant", content=x)
TOPICS = ["harbour town", "night train", "glass maker", "flooded library", "mountain hut", "clock tower", "circus tent", "salt mine", "lighthouse keeper", "paper mill", "tram depot", "bee keeper"]
def argv(m, ram):
    a, o = C[m + "_" + PL]["argv"], []; i = 0
    while i < len(a):
        x = a[i]; v = a[i + 1] if i + 1 < len(a) and not re.match(r"--?[a-z]", a[i + 1]) else None; i += 1 if v is None else 2
        if x in ("--slot-save-path", "--api-key-file", "--threads"): continue
        if x == "--cache-ram": own = v; continue
        if UMA and x == "--parallel": v = "4"          # four chats are needed; Studio plans two there
        if UMA and x == "-c": v = "131072"
        if v and v.startswith("@F:"): v = "%s/%s%s" % (MD, FILES[m][0], v[3:])
        o += [x] if v is None else [x, v]
    return o + ["--cache-ram", "0" if ram == "0" else locals().get("own") or "8192", "--host", "127.0.0.1", "--port", str(PORT)]
def start(m, arm, r, ram):
    env = {**BASE, **C[m + "_" + PL]["env"]}; tag = "%s_%s%s_%d" % (m, arm, "" if ram == "0" else "P", r); lf = "%s/srv_%s.log" % (O, tag)
    if arm == "on": env[SW] = "1"
    row = dict(model=m, arm=arm, round=r, ram=ram, cells={}, texts={}, before=F[-1]); t0 = time.time(); del F[:-1]; f = open(lf, "w"); p = subprocess.Popen([EXE] + argv(m, ram), stdout=f, stderr=subprocess.STDOUT, env=env)
    def rec(cell, x):
        s, t = x; row["cells"].setdefault(cell, []).append([t["prompt_n"], t["prompt_ms"], t["predicted_n"], t["predicted_ms"], t.get("draft_n") or 0, t.get("draft_n_accepted") or 0]); row["texts"].setdefault(cell, []).append(hashlib.sha1(s.encode()).hexdigest()[:8]); return s
    try:
        while True:
            if p.poll() is not None or time.time() - t0 > 900: raise RuntimeError("did not start: " + open(lf, errors="replace").read()[-600:])
            try:
                if http("health", t=3).get("status") == "ok": break
            except OSError: time.sleep(.5)
        row["load_s"] = time.time() - t0; W = lambda i, n: T[i:i + int(n * Z)]
        ask([U("Say hi.")], 24, 0); ask([U(W(1100000, 35000) + "\nSay hi.")], 24, 0); ask([U("Say hello.")], 24, 0)
        def scene(k, i):
            tp = TOPICS[i]; c = [U("Write a story about a %s. At least 400 words." % tp)]; s = rec(k + " write", ask(c, 256, 0)); c += [A(s), U("Now describe the weather in it, at least 300 words.")]; rec(k + " follow", ask(c, 192, 0))
            for q in range(2): rec(k + " 8K", ask([U(tp + str(q) + "\n" + W(600000 + (i * 2 + q) * 36000, 35000) + "\n\nReply with one word.")], 1, 0))
        def two(k, i):
            a = [[U("Write a story about a %s. At least 400 words." % TOPICS[i + j])] for j in (0, 1)]; t1 = time.time()
            with cf.ThreadPoolExecutor(2) as ex: r2 = list(ex.map(lambda j: ask(a[j], 256, j), (0, 1)))
            for x in r2: rec(k + " write", x)
            row["cells"][k + " wall"] = [[0, 0, sum(x[1]["predicted_n"] for x in r2), (time.time() - t1) * 1e3, 0, sum(x[1].get("draft_n_accepted") or 0 for x in r2)]]
        idle = lambda slot, i, n: ask([U(W(i, n) + "\n\nWhat is the text about? One sentence.")], 32, slot)
        scene("a", 0); two("d0", 1); ask([U("Say hello.")], 24, 0); idle(1, 0, 35000); scene("b", 3); idle(2, 100000, 35000); idle(3, 200000, 140000); scene("c", 4); two("d3", 5)
    except Exception as x: row["error"] = repr(x)[:800]
    p.terminate()
    try: p.wait(60)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
    f.close(); L = open(lf, errors="replace").read(); row.update(low=min(F), seen=L.count("active chat only"), parked=L.count("saving idle slot"), slots=re.findall(r"n_slots = (\d+)", L)[:1], bad=re.findall(r"[^\n]*(?:failed to alloc|out of memory|GGML_ASSERT|non-finite)[^\n]*", L)[:3])
    open(O + "/rows.jsonl", "a").write(json.dumps(row) + "\n"); s = {k: step(v) if "8K" not in k else pps(v) for k, v in row["cells"].items()}
    print(time.strftime("%T"), "ROW", tag, "%.0f s" % (time.time() - t0), "before", row["before"], "low", row["low"], "seen", row["seen"], "parked", row["parked"], row["slots"], " ".join("%s %.2f" % kv for kv in s.items()), row.get("error", ""), row["bad"] or "", flush=True); time.sleep(3)
step = lambda v: sum(x[3] for x in v) / max(1, sum(x[2] - 1 - x[5] for x in v)); pps = lambda v: 1e3 * sum(x[0] for x in v) / max(1e-9, sum(x[1] for x in v))
def rows(): return [json.loads(l) for l in open(O + "/rows.jsonl")] if os.path.exists(O + "/rows.jsonl") else []
def val(R, m, ram0, arm, k): return [(1 / step(r["cells"][k]) if "8K" not in k else pps(r["cells"][k])) for r in R if r["model"] == m and (r["ram"] == "0") == ram0 and r["arm"] == arm and k in r["cells"] and "error" not in r]
CELLS = ["a write", "a follow", "a 8K", "b write", "b follow", "b 8K", "c write", "c follow", "c 8K", "d0 write", "d0 wall", "d3 write", "d3 wall"]
def speed(m, ram):
    seq = ["off", "on", "on", "off", "off", "on"] if ram == "0" else ["off", "on", "on", "off"]
    for i, a in enumerate(seq): start(m, a, i, ram)
    if ram == "0":
        sp = {k: (lambda v: max(v) / min(v) - 1 if v else 9)(val(rows(), m, True, "off", k)) for k in CELLS if "wall" not in k}; w = [k for k in sp if sp[k] > .015]
        if w and time.time() < END: print("SPREAD over 1.5 %", m, {k: round(sp[k], 4) for k in w}, "-> one more block", flush=True); [start(m, a, 6 + i, ram) for i, a in enumerate(["off", "on", "on", "off"])]
def judge():
    R = rows(); ok = True
    for m in dict.fromkeys(r["model"] for r in R):
        for z in (True, False):
            S = [r for r in R if r["model"] == m and (r["ram"] == "0") == z]
            if not S: continue
            n = "stay" if z else "park"; e = [r for r in S if "error" in r or r["bad"] or (r["seen"] > 0) != (r["arm"] == "on")]
            if e: ok = False; print("JUDGE", m, n, "VOID starts", [(r["arm"], r["round"], r["seen"], r.get("error", "")[:200], r["bad"]) for r in e])
            for k in CELLS:
                a, b = val(R, m, z, "off", k), val(R, m, z, "on", k)
                if not a or not b: ok = False; print("JUDGE", m, n, k, "MISSING"); continue
                sp = max(a) / min(a) - 1; x = med(b) / med(a); lim = 1.05 if z and m == "g26" and k[0] in "bc" else .99 if z or sp <= .01 else .98; good = x >= lim or "wall" in k; v = "(not judged)" if "wall" in k else "PASS" if good else "FAIL"; v = "NOT MEASURED" if sp > .03 and "wall" not in k else v; ok &= v in ("PASS", "(not judged)")
                f = (lambda q: "%.2f ms" % (1 / q)) if "8K" not in k else (lambda q: "%.0f tok/s" % q); print("JUDGE %-4s %-4s %-9s off %-11s on %-11s %.3fx limit %.2f off spread %.2f%% n %d+%d %s" % (m, n, k, f(med(a)), f(med(b)), x, lim, 100 * sp, len(a), len(b), v))
            lo = {a: min(r["low"] for r in S if r["arm"] == a) for a in ("off", "on")}; g = lo["on"] >= lo["off"] - 16; ok &= g; print("JUDGE", m, n, "lowest free MiB off", lo["off"], "on", lo["on"], "PASS" if g else "FAIL", "| parked", [r["parked"] for r in S], "| texts equal to the first off start: on", sum(r["texts"] == S[0]["texts"] for r in S if r["arm"] == "on"), "off", sum(r["texts"] == S[0]["texts"] for r in S if r["arm"] == "off"), "of", len(S) // 2)
    print("VERDICT SPEED", "PASS" if ok else "NOT PASSED", flush=True)
def acc(m):
    G = {"g26": "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "q59": "Qwen3.5-9B-UD-Q4_K_XL.gguf"}[m]; mp = MD + "/" + FILES[m][0] + G; K = P + "/klu"; shutil.copy(H + "/klu", K); os.chmod(K, 0o755); D = O + "/tmp"; shutil.rmtree(D, ignore_errors=True); os.makedirs(D); X = collections.defaultdict(list)
    def run(txt, name, old, ub="512", on=False):
        e = {**BASE, "KL_SLOTS": "4", "GGML_CUDA_INPUT_BATCH": "1", "GGML_CUDA_POOL_CROSS_FLUSH": "1"}
        if old: e["KL_OLD"] = str(old)
        if on: e[SW] = "1"
        r = subprocess.run([K, "run", mp, H + "/" + txt, str(int(8192 * Z)), str(int(512 * Z)), str(int(512 * Z)), "1", ub, "%s/%s.bin" % (D, name)], capture_output=True, text=True, errors="replace", env=e, timeout=900); o = r.stdout + r.stderr
        if r.returncode or ("active chat only" in o) != on and Z == 1: print("VOID", txt, name, old, "rc", r.returncode, "seen", "active chat only" in o, o[-500:]); raise SystemExit(4)
        print("  ran", txt, name, old, " ".join(re.findall(r"RUN .*?decode [0-9.]+ tok/s", o)), flush=True)
    def cmp(txt, old, a, b):
        subprocess.run([K, "cmp", "%s/%s.bin" % (D, a), "%s/%s.bin" % (D, b), D + "/k.bin"], env=BASE, check=True); d = open(D + "/k.bin", "rb").read(); _, p, q, _ = struct.unpack("4i", d[:16]); x = array.array("f"); x.frombytes(d[16:])
        for n, s, t in (("prompt", 0, p), ("single", p, p + q)):
            w = [(x[4 * i], x[4 * i + 1], x[4 * i + 2] - x[4 * i + 3]) for i in range(s, t)]; X[old, n, a, b].append(w); g = [st.fmean(c) for c in zip(*w)]; print("  %-16s idle %-5s %-6s %-5s against %-5s KL %.6f same top %.2f%% NLL change %+.5f" % (txt, old, n, b, a, g[0], 100 * g[1], g[2]), flush=True)
    for txt in os.environ.get("KR_TEXTS", "gemma_chat.txt,gemma_chat2.txt,gemma_chat3.txt,gemma_chat4.txt").split(","):
        run(txt, "alone", 0)
        for old in map(int, os.environ.get("KR_OLD", "8192,32768").split(",")):
            run(txt, "off", old); run(txt, "on", old, on=True); run(txt, "ub", old, ub="256"); run(txt, "shift", old + 1024)
            for a, b in (("off", "on"), ("off", "ub"), ("off", "shift"), ("alone", "off"), ("alone", "on"), ("alone", "shift")): cmp(txt, old, a, b)
    M = lambda w, i: st.fmean(z[i] for z in w); good = r2 = True; br = {"on": [], "shift": []}; cases = 0
    for old in dict.fromkeys(k[0] for k in X):
        for n in ("prompt", "single"):
            J = lambda a, b: [z for w in X[old, n, a, b] for z in w]; on, ub, sh = J("off", "on"), J("off", "ub"), J("off", "shift"); r1 = M(ub, 0) < .05 and M(on, 0) <= M(ub, 0) and abs(M(on, 2)) <= max(.002, abs(M(ub, 2))); x = M(J("alone", "on"), 0) / max(1e-12, M(J("alone", "off"), 0)); good &= r1; r2 &= x <= 1.25
            print("ACC %s idle %-5s %-6s KL off-on %.6f off-ub %.6f off-shift %.6f | NLL on %+.5f ub %+.5f shift %+.5f | KL from alone: off %.6f on %.6f shift %.6f (on/off %.3f) | R1 %s R2 %s" % (m, old, n, M(on, 0), M(ub, 0), M(sh, 0), M(on, 2), M(ub, 2), M(sh, 2), M(J("alone", "off"), 0), M(J("alone", "on"), 0), M(J("alone", "shift"), 0), x, "PASS" if r1 else "FAIL", "PASS" if x <= 1.25 else "FAIL"))
            for i, u in enumerate(X[old, n, "off", "ub"]):
                cases += n == "single"
                for b in br:
                    w = X[old, n, "off", b][i]
                    if not (M(w, 0) <= M(u, 0) and abs(M(w, 2)) <= max(.002, abs(M(u, 2)))): br[b].append((i + 1, old, n))
    s = {b: [z for (o, n, a, c), W in X.items() if n == "single" and a == "off" and c == b for w in W for z in w] for b in ("on", "shift")}; bl = lambda w: [st.fmean(z[2] for z in w[i:i + 32]) for i in range(0, len(w), 32)]; se = st.stdev(bl(s["on"])) / len(bl(s["on"])) ** .5; k = M(s["on"], 0) / max(1e-12, M(s["shift"], 0)); sg = lambda b: [q for q in br[b] if q[2] == "single"]
    r3 = len(sg("on")) <= len(sg("shift")) + 1 and k <= 1.5 and abs(M(s["on"], 2)) <= 2 * se
    print("ACC %s single texts over the December rule: on %d %s, shift %d %s, of %d | KL on/shift %.3f | NLL change on %+.5f, standard error %.5f, shift %+.5f | R3 rounding %s" % (m, len(sg("on")), sg("on"), len(sg("shift")), sg("shift"), cases, k, M(s["on"], 2), se, M(s["shift"], 2), "YES" if r3 else "NO")); print("VERDICT ACC", m, "PASS" if good and r2 else "NOT PASSED", flush=True); shutil.rmtree(D, ignore_errors=True)
if __name__ == "__main__":
    print("host", platform.platform(), "memory MiB", TOT, "free", F[-1], subprocess.run([EXE, "--version"], env=BASE, capture_output=True, text=True).stderr.strip().splitlines()[-2:], flush=True)
    for x in sys.argv[5:]:
        k, _, m = x.partition(":")
        if time.time() > END and k != "judge": print("NOT RUN, out of time:", x, flush=True); continue
        try: speed(m, "0") if k == "speed" else speed(m, "own") if k == "park" else acc(m) if k == "acc" else judge()
        except SystemExit: print("VERDICT", x, "VOID", flush=True)
