#!/usr/bin/env python3
"""rep.py WORK OLD NEW [--judge-only]: runs seq + strict of pics.py several times for two published packages in turns, then judges by LIMITS.txt, then runs the arms that only inform. Plain Python 3 + huggingface_hub."""
import glob, hashlib, itertools, json, math, os, re, statistics as st, subprocess, sys, tarfile, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); W, OLD, NEW = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]; RES = W + "/rep"; os.makedirs(RES, exist_ok=True)
WORDS = {"red circle": ("red", "circle|round|ball|disc|dot"), "blue square": ("blue", "square|rectangle|box"), "green triangle": ("green", "triang"), "two yellow circles": ("yellow", "circle|round|ball|disc|dot")}; ORDER = ["red circle", None, "blue square", "green triangle", "two yellow circles", "red circle"]
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)


def instrument():
    """pics.py as it is, but it also keeps every single pair and the answers of the strict part, and STRICT_PAR sets the slots of that part"""
    s = open(H + "/pics.py", encoding="utf-8").read(); assert hashlib.sha256(s.encode()).hexdigest().startswith("6e6285ca1baa"), "not the frozen pics.py"
    for a, b in (("by = {}; v = []\n", "by = {}; v = []; TX = []\n"), ("r.append((\"%s, %s\" % (P[i][0], (\"colour\", \"shape\")[w]),", "RAW.append(dict(what=P[i][0], part=w, v=v, text=TX)); r.append((\"%s, %s\" % (P[i][0], (\"colour\", \"shape\")[w]),"),
                 ("by.setdefault(j[\"id_slot\"], [[], []])", "TX.append((k, j[\"id_slot\"], j[\"content\"])); by.setdefault(j[\"id_slot\"], [[], []])"), ("def strict():", "RAW = []\ndef strict():"),
                 ("json.dump(res, open(O + \"/strict.json\", \"w\"), indent=1)", "json.dump(res, open(O + \"/strict.json\", \"w\"), indent=1); json.dump(RAW, open(O + \"/raw.json\", \"w\"))"), ("strict, (\"--parallel\", \"2\", \"--kv-unified\",", "strict, (\"--parallel\", os.environ.get(\"STRICT_PAR\", \"2\"), \"--kv-unified\",")):
        assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
    open(H + "/pics_raw.py", "w", encoding="utf-8").write(s)


def run(arm, k, tag, more=("--cpu-moe",), env=(), tmo=1500):
    o = "%s/%s_%s_%d" % (RES, arm, tag.rsplit("-", 1)[1], k); os.makedirs(o, exist_ok=True); b = os.path.dirname(glob.glob("%s/%s/**/llama-server" % (W, tag), recursive=True)[0]); t = time.time()
    try: r = subprocess.run([sys.executable, "-u", H + "/pics_raw.py", "q4s_" + tag, b, *MODEL, o, *more], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=tmo, env=dict(os.environ, PARTS="seq,strict", PYTHONUTF8="1", **dict(env))).stdout
    except subprocess.TimeoutExpired: r = "TIMEOUT"
    open(o + "/pics.txt", "w").write(r); v = read(o)
    log("RUN %s %s %d, %.0f s: seq %s | strict %s | wrong answers %s" % (arm, tag, k, time.time() - t, " ".join("%.3f" % x for x in v["seq"]), " ".join("%.3f" % max(x) for x in v["strict"]) or "-", v["wrong"]) if v else "RUN %s %s %d NOT COMPLETE: %s" % (arm, tag, k, r[-300:]))


def read(o):
    p = glob.glob(o + "/pics_*/"); t = open(o + "/pics.txt").read(); q = [float(x) for x in re.findall(r"^PICS \S+ seq, .*?moved ([\d.]+) ", t, re.M)]
    if not p or not os.path.exists(p[0] + "raw.json") or len(q) != 5: return None
    raw = json.load(open(p[0] + "raw.json")); ref, got = json.load(open(p[0] + "seq.json")); wrong = []; ok = lambda s, w: all(re.search(x, s.lower().replace("\n", " ")) for x in w)
    for what, x in list(zip(WORDS, ref)) + [(n, g) for n, g in zip(ORDER, got) if n]:
        if not ok(x["text"], WORDS[what]) or what == "two yellow circles" and not re.search(r"two|2|circles", x["text"].lower()): wrong.append((what, x["text"][:100]))
    for x in raw:
        for _, _, s in x["text"]:
            if not ok(s, (WORDS[x["what"]][x["part"]],)): wrong.append((x["what"] + ", one word", s[:60]))
    return {"seq": q, "strict": [[a for a, _ in x["v"]] for x in raw], "same": sum(e for x in raw for _, e in x["v"]), "pairs": sum(len(x["v"]) for x in raw), "wrong": wrong, "text": [x["text"][:60] for x in ref + got]}


def larger(new, old):
    """one-sided Mann-Whitney test with ties: p that the new values are not larger"""
    a = sorted([(x, 1) for x in new] + [(x, 0) for x in old]); r = 0.0; tie = 0.0; i = 0; n, m = len(new), len(old); N = n + m
    while i < N:
        j = i
        while j < N and a[j][0] == a[i][0]: j += 1
        r += (i + 1 + j) / 2 * sum(k for _, k in a[i:j]); tie += (j - i) ** 3 - (j - i); i = j
    u = r - n * (n + 1) / 2; s = math.sqrt(n * m / 12 * (N + 1 - tie / (N * (N - 1)))) or 1e-9; return 0.5 * math.erfc((u - n * m / 2 - 0.5) / s / math.sqrt(2)), u / (n * m)


def judge(A, B, rounds):
    """A old, B new: lists of read() -> verdict text"""
    allv = lambda R: [x for v in R for x in v["seq"] + sum(v["strict"], [])]; a, b = allv(A), allv(B); over = lambda v: sum(x > 0.3 for x in v)
    if len(A) != rounds or len(B) != rounds: return "VOID: %d and %d complete runs" % (len(A), len(B))
    p, u = larger(b, a); w = [x for v in B for x in v["wrong"]]; wo = [x for v in A for x in v["wrong"]]
    print("MOVEMENTS old: %d, median %.4f, largest %.3f, above 0.3: %d | new: %d, median %.4f, largest %.3f, above 0.3: %d | rank test p = %.4f, share of pairs in which new is larger %.3f" % (len(a), st.median(a), max(a), over(a), len(b), st.median(b), max(b), over(b), p, u))
    print("WRONG ANSWERS old %s | new %s" % (wo, w))
    for n, f in (("seq", lambda v: v["seq"]), ("strict", lambda v: sum(v["strict"], []))): x, y = [z for v in A for z in f(v)], [z for v in B for z in f(v)]; print("INFO %s alone: old median %.4f, above 0.3: %d | new median %.4f, above 0.3: %d | p %.4f" % (n, st.median(x), over(x), st.median(y), over(y), larger(y, x)[0]))
    for k, n in enumerate(x for x in ORDER if x): print("INFO seq %s: old %s | new %s" % (n, sorted({v["seq"][k] for v in A}), sorted({v["seq"][k] for v in B})))
    m = [st.mean(allv([v])) for v in A + B]; d = lambda ix: st.mean(m[i] for i in ix) - st.mean(m[i] for i in range(len(m)) if i not in ix); z = d(range(rounds, 2 * rounds)); c = list(itertools.combinations(range(2 * rounds), rounds)); print("INFO runs as units (values of one run belong together): mean movement of the new one %+.4f, permutation p %.4f" % (z, sum(d(x) >= z - 1e-12 for x in c) / len(c)))
    bad = (["(a) %d wrong answers" % len(w)] if w else []) + (["(b) rank test p %.4f" % p] if p < 0.05 else []) + (["(b) %d movements above 0.3 against %d" % (over(b), over(a))] if over(b) > over(a) + 2 else []); return "STOP: " + ", ".join(bad) if bad else "PASS"


def selftest():
    import random; g = random.Random(1); mk = lambda f, wrong=(): {"seq": [f() for _ in range(5)], "strict": [[f() for _ in range(4)] for _ in range(8)], "wrong": list(wrong)}; q = lambda: g.random() * 0.25; big = lambda: g.random() * 0.4; A = [mk(q) for _ in range(5)]
    got = [judge(A, [mk(q) for _ in range(5)], 5), judge(A, [mk(big) for _ in range(5)], 5), judge(A, [mk(q, [("x", "y")] * (i == 2)) for i in range(5)], 5), judge(A, A[:4], 5)]; want = ["PASS", "STOP: (b)", "STOP: (a)", "VOID"]; ok = all(x.startswith(y) for x, y in zip(got, want)); print("SELFTEST", got, "ok" if ok else "BAD"); return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv: instrument(); sys.exit(not selftest())
    print(open(H + "/LIMITS.txt").read()); instrument(); T0 = time.time()
    for t in (OLD, NEW):
        f = W + "/p.tgz"; urllib.request.urlretrieve("https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-linux-x64-vulkan.tar.gz" % (t, t), f); os.makedirs(W + "/" + t, exist_ok=True); tarfile.open(f).extractall(W + "/" + t); log("package", t, hashlib.sha256(open(f, "rb").read()).hexdigest()); os.remove(f)
    from huggingface_hub import hf_hub_download as dl
    P = [dl("unsloth/Qwen4-35B-A3B-GGUF", x, local_dir=W + "/m/q4s") for x in ["UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-0000%d-of-00002.gguf" % i for i in (1, 2)] + ["mmproj-F16.gguf"]]; MODEL = [P[0], P[2]]; log("model here")
    PH = os.environ.get("PHASE", "main"); R = 5 if PH == "main" else 1   # arms: its own machine, so the verdict does not wait for it
    for k in range(R):
        for t in ((OLD, NEW), (NEW, OLD))[k % 2]: run("main", k, t)
    G = lambda arm, t: [v for v in (read(o) for o in sorted(glob.glob("%s/%s_%s_*" % (RES, arm, t.rsplit("-", 1)[1])))) if v]
    if PH == "main": v = judge(G("main", OLD), G("main", NEW), R); print("VERDICT VKQ4REP", v, flush=True); open(RES + "/VERDICT.txt", "w").write(v + "\n"); print("==== REP OVER", flush=True); sys.exit(0)
    for arm, more, env in (("main", ("--cpu-moe",), {}), ("oneslot", ("--cpu-moe",), {"STRICT_PAR": "1"}), ("oncard", (), {}), ("cpu", ("--cpu-moe", "-dev", "none"), {"WANT": "cpu"})):   # where does the part that is not repeatable come from
        for k in range(0 if arm == "main" else 1 if arm == "cpu" else 2):
            for t in (OLD, NEW)[::1 if k % 2 == 0 else -1]:
                if time.time() - T0 < 6600: run(arm, k, t, more, env.items())
        for t in (OLD, NEW): [print("INFO arm %s, %s: %d of %d pairs equal to the last bit, above 0.3: %d, largest %.3f" % (arm, t, x["same"], x["pairs"], sum(z > 0.3 for z in x["seq"] + sum(x["strict"], [])), max(x["seq"] + sum(x["strict"], []))), flush=True) for x in G(arm, t)]
    print("==== REP OVER", flush=True)
