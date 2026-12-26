"""gate.py run|judge OUT: Radeon speed check of the hotfix package of b13683 (12-25) against public b13656-mix-4a00bd3 ("hot3" in the tables) on an R9700, Studio's launch. One sampled request goes first in every start.
Arms: H1 and H2 = hot3 twice (the noise), NEW = the new package. One server start per arm and round, order rotated. ARMS="H1=hot3 H2=hot3 NEW=new NOX=new:VAR=0,VAR2=1", MODELS="q59 g26 ink".
Cell value of a start: tokens / time over all its requests of that kind. Per round NEW / sqrt(H1 * H2). OLD = d67e382, compared the same way as NEW / OLD. Limit of main, 12-24 17:15: at least 0.995 in every cell (mean of the rounds).
PASS: the mean is at least 0.995. FAIL: the upper end of the 95% range (t, rounds) is below 0.995. OPEN: mean below 0.995, but the range reaches it; 3 rounds, up to MAXR while a cell is not PASS."""
import collections, glob, json, math, os, re, statistics as st, subprocess, sys, threading, time, urllib.request
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}; CELLS = ("prompt 8K", "prompt 16K", "writing", "writing after 8K", "writing after 16K"); BAD = r"[^\n]*(?:failed to alloc|out of memory|GGML_ASSERT|hipErrorOutOfMemory|Segmentation|OutOfDeviceMemory)[^\n]*"
def stat(rows, m, a, c, h=("H1", "H2")):   # (mean ratio, low, high, rounds, A/A ratios)
    v = {(r["arm"], r["round"]): r["cells"].get(c) for r in rows if r["model"] == m and r.get("cells")}; R = sorted(r for x, r in v if x == a and v.get((a, r)) and v.get((h[0], r)) and v.get((h[1], r)))
    if len(R) < 2: return None
    q = [math.log(v[a, r] / math.sqrt(v[h[0], r] * v[h[1], r])) for r in R]; e = T95.get(len(R), 2.571) * st.stdev(q) / math.sqrt(len(R)); u = st.mean(q); return math.exp(u), math.exp(u - e), math.exp(u + e), len(R), [v[h[1], r] / v[h[0], r] for r in R], st.mean(v[h[0], r] for r in R)
REFS = (("H1", "H2"), ("OLD", "OLD"))
def word(s): return "RUNS MISSING" if s is None else "PASS" if s[0] >= .995 else "FAIL" if s[2] < .995 else "OPEN"
def rowsof(O): return [json.loads(l) for l in open(O + "/rows.jsonl")] if os.path.exists(O + "/rows.jsonl") else []
def judge(O, models=None):
    rows = rowsof(O); models = models or list(dict.fromkeys(r["model"] for r in rows)); new = [a for a in dict.fromkeys(r["arm"] for r in rows) if a not in ("H1", "H2", "OLD", "WARM")]; res = collections.Counter(); out = []
    for a in new:
        out += ["", "| %s against hot3 | hot3 tok/s | ratio | 95%% range | rounds | hot3 again | |" % a, "|---|---:|---:|---|---:|---|---|"]
        for m in models:
            for c in CELLS:
                s = stat(rows, m, a, c); w = word(s); res[a, w] += 1
                out.append("| %s, %s | - | - | - | - | - | %s |" % (m, c, w) if s is None else "| %s, %s | %.1f | %.4f | %.4f to %.4f | %d | %.4f to %.4f | %s |" % (m, c, s[5], s[0], s[1], s[2], s[3], min(s[4]), max(s[4]), w))
    old = collections.Counter(); has = any(r["arm"] == "OLD" for r in rows)
    if has and "NEW" in new:
        out += ["", "| NEW against d67e382 | d67e382 tok/s | ratio | 95% range | rounds | |", "|---|---:|---:|---|---:|---|"]
        for m in models:
            for c in CELLS:
                z = stat(rows, m, "NEW", c, ("OLD", "OLD")); w = word(z); old[w] += 1; out.append("| %s, %s | - | - | - | - | %s |" % (m, c, w) if z is None else "| %s, %s | %.1f | %.4f | %.4f to %.4f | %d | %s |" % (m, c, z[5], z[0], z[1], z[2], z[3], w))
    for m in models:
        q = [r for r in rows if r["model"] == m and r.get("cells")]; ref = next((r["texts"] for r in q if r["arm"] == "H1"), None)
        for a in ["H1", "H2", "OLD"] + new:
            z = [r for r in q if r["arm"] == a]
            if not z: continue
            same = sum(x == y for r in z for x, y in zip(r["texts"], ref or [])); n = sum(len(r["texts"]) for r in z); d = [r["draft"] for r in z]
            out.append("%s %s: texts as in the first hot3 start %d of %d; lowest free card memory %d MiB, lasting 100 ms %d MiB; accepted drafts %s; GPU stopped %d ms" % (m, a, same, n, min(r["free"] for r in z), min(r["free100"] for r in z), "%d of %d" % (sum(x[0] for x in d), sum(x[1] for x in d)), max(r["evicted"] for r in z)))
            for i, t in enumerate(z[0]["texts"]):
                if ref and t != ref[i]: k = next((j for j, (x, y) in enumerate(zip(t, ref[i])) if x != y), min(len(t), len(ref[i]))); out.append("   request %d differs at character %d: %r | hot3 %r" % (i, k, t[max(0, k - 30):k + 50], ref[i][max(0, k - 30):k + 50])); break
    er = [r for r in rows if (r.get("error") or r.get("alloc")) and r["arm"] != "WARM"]; out += ["ERROR %s %s round %d: %s" % (r["model"], r["arm"], r["round"], str(r.get("error") or r["alloc"])[:300]) for r in er]
    for a in new:
        w = "FAIL" if res[a, "FAIL"] or any(r["arm"] == a for r in er) else "OPEN" if res[a, "OPEN"] or res[a, "RUNS MISSING"] or er else "PASS"; out.append("VERDICT %s: %s (%d cells pass, %d fail, %d open, %d missing)" % (a, w, res[a, "PASS"], res[a, "FAIL"], res[a, "OPEN"], res[a, "RUNS MISSING"]))
    if old: out.append("VERDICT against d67e382: %s (%d cells pass, %d fail, %d open, %d missing)" % ("FAIL" if old["FAIL"] else "OPEN" if old["OPEN"] or old["RUNS MISSING"] else "PASS", old["PASS"], old["FAIL"], old["OPEN"], old["RUNS MISSING"]))
    open(O + "/VERDICT.txt", "w").write("\n".join(out) + "\n"); return out
def run(O):
    W = os.environ["F3_W"]; PL = json.load(open(W + "/kit/plans.json")); T = open(W + "/kit/wiki.test.raw", encoding="utf-8").read(); PORT = 18437; END = time.time() + float(os.environ.get("LIMIT", "4200")); TAG = os.environ.get("TAG", "")
    A = []
    for x in os.environ.get("ARMS", "H1=hot3 H2=hot3 OLD=old NEW=new").split(): n, z = x.split("=", 1); b, _, e = z.partition(":"); A.append((n, b, dict(y.split("=", 1) for y in e.split(",") if y)))
    C = max(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"), key=lambda f: int(open(f.replace("used", "total")).read())); TOT = int(open(C.replace("used", "total")).read()) >> 20; F = []
    def samp():
        while True: F.append(TOT - (int(open(C).read()) >> 20)); time.sleep(0.05)
    threading.Thread(target=samp, daemon=True).start()
    ev = lambda: sum(int(open(f).read()) for f in glob.glob("/sys/class/kfd/kfd/proc/*/stats_*/evicted_ms"))  # noqa: E731
    P8, P16, P32, w = 35000, 69500, 139000, [T[i * 35000:(i + 1) * 35000] for i in range(3)]; w2 = [T[200000 + i * 139000:200000 + (i + 1) * 139000] for i in range(2)]; w3 = [T[500000 + i * 69500:500000 + (i + 1) * 69500] for i in range(2)]; assert len(w3[-1]) == P16 and len(w2[-1]) == P32 and len(w[-1]) == P8
    ASK = ["Write an original story of about 600 words about a lighthouse keeper who finds a map in a bottle.", "Write a Python program that simulates a small library: books, members, loans and fines, with comments.", "Explain in detail how a refrigerator works, to a curious teenager.", "Compare three ways to organise a week of study for an exam, with their advantages and risks."]
    REQ = [("writing", a, 256) for a in ASK] + [("8K", x + "\n\nExplain the main points of this text to a student, in your own words.", 128) for x in w] + [("16K", x + "\n\nWrite a dialogue between two people who disagree about this text.", 192) for x in w3]
    def http(p, d=None, t=900): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/%s" % (PORT, p), json.dumps(d).encode() if d else None, {"Content-Type": "application/json"}), timeout=t))
    def ask(m, x, n, temp=0):
        d = dict(messages=[dict(role="user", content=x)], max_tokens=n, temperature=temp, seed=1, cache_prompt=False)
        if m != "ink": d["chat_template_kwargs"] = {"enable_thinking": False}
        j = http("v1/chat/completions", d); g = j["choices"][0]["message"]; return (g.get("reasoning_content") or "") + (g.get("content") or ""), j["timings"]
    for m in os.environ.get("MODELS", "q59 g26 ink").split():
        argv = [x.replace("/root/w/models/f3", os.environ["F3_MD"]) for x in PL[m]["argv"]]
        for r in range(int(os.environ.get("MAXR", "6"))):
            if r >= int(os.environ.get("MINR", "3")) and all(word(stat(rowsof(O), m, a[0], c, h)) == "PASS" for a in A if a[0] not in ("H1", "H2", "OLD") for c in CELLS for h in REFS if any(x[0] == h[0] for x in A)): break
            if time.time() > END - 200: print("TIME IS UP before", m, "round", r, flush=True); break
            k = r % len(A); order = A[k:] + A[:k]; order = order[::-1] if r >= len(A) else order
            if r == 0 and not getattr(run, "warm", 0): run.warm = 1; order = [("WARM", *A[0][1:])] + order   # 12-23 trial: the first start on a cold card is 1.8% faster, so it is not counted
            for n, b, e in order:
                X = W + "/bins/" + b; env = {x: y for x, y in os.environ.items() if not x.startswith(("GGML_", "LLAMA_"))}; env.update(PL[m]["env"]); env.update(e); env["LD_LIBRARY_PATH"] = X; lf = "%s/srv_%s_%s_%s%d.log" % (O, m, n, TAG, r); row = dict(model=m, arm=n, round=r, env=e); f = open(lf, "w"); t0 = time.time()
                p = subprocess.Popen([X + "/llama-server"] + argv + ["--host", "127.0.0.1", "--port", str(PORT)], stdout=f, stderr=subprocess.STDOUT, env=env)
                try:
                    while True:
                        if p.poll() is not None or time.time() - t0 > 400: raise RuntimeError("server did not start: " + open(lf, errors="replace").read()[-400:])
                        try:
                            if http("health", t=3).get("status") == "ok": break
                        except OSError: time.sleep(0.5)
                    row["load_s"] = round(time.time() - t0, 1); ask(m, "Tell me something surprising about octopuses.", 48, 0.8); ask(m, w[2][:9000] + "\n\nSummarise.", 32); F.clear(); e0 = ev(); g = collections.defaultdict(lambda: [0, 0, 0, 0]); tx = []; dr = [0, 0]; raw = []
                    for c, x, nt in REQ:
                        s, t = ask(m, x, nt); q = g[c]; tx.append(s); q[0] += t["prompt_n"]; q[1] += t["prompt_ms"]; q[2] += t["predicted_n"]; q[3] += t["predicted_ms"]; dr[0] += t.get("draft_n_accepted", 0); dr[1] += t.get("draft_n", 0); raw.append([c, t["prompt_n"], round(t["prompt_ms"], 1), t["predicted_n"], round(t["predicted_ms"], 1)])
                    L = list(F); row.update(cells={"prompt 8K": 1e3 * g["8K"][0] / g["8K"][1], "prompt 16K": 1e3 * g["16K"][0] / g["16K"][1], "writing": 1e3 * g["writing"][2] / g["writing"][3], "writing after 8K": 1e3 * g["8K"][2] / g["8K"][3], "writing after 16K": 1e3 * g["16K"][2] / g["16K"][3]}, raw=raw, texts=tx, draft=dr, free=min(L), free100=min(max(L[i:i + 3]) for i in range(max(1, len(L) - 2))), evicted=ev() - e0)
                except Exception as x: row["error"] = repr(x)[:600]
                p.terminate()
                try: p.wait(60)
                except subprocess.TimeoutExpired: p.kill(); p.wait()
                f.close(); a = re.findall(BAD, open(lf, errors="replace").read())
                if a: row["alloc"] = a[0]
                open(O + "/rows.jsonl", "a").write(json.dumps(row) + "\n"); print(time.strftime("%T"), m, "round", r, n, "%.0f s" % (time.time() - t0), " ".join("%.1f" % v for v in row.get("cells", {}).values()), "free", row.get("free100"), row.get("error", row.get("alloc", ""))[:300], flush=True); time.sleep(3)
            for a in A:
                if a[0] not in ("H1", "H2", "OLD"): print("   ", m, "after", r + 1, "rounds", a[0], " ".join("%s %.4f" % (word(s), s[0]) if (s := stat(rowsof(O), m, a[0], c)) else "-" for c in CELLS), flush=True)
    print("\n".join(judge(O)), flush=True)
if __name__ == "__main__": run(sys.argv[2]) if sys.argv[1] == "run" else print("\n".join(judge(sys.argv[2])))
