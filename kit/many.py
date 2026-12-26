#!/usr/bin/env python3
"""many.py WORK OLD NEW: the seq part of pics.py with the 40 pictures of set.json for two published packages, judged by LIMITS.txt. Plain Python 3 + huggingface_hub."""
import glob, hashlib, json, math, os, re, statistics as st, subprocess, sys, tarfile, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); W, OLD, NEW = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]; RES = W + "/many"; S = json.load(open(H + "/set.json")); NAMES = [x[0] for x in S]
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True); right = lambda t, w: all(re.search(x, t.lower().replace("\n", " ")) for x in w)


def instrument():
    """pics.py as it is, but the seq part takes its pictures and questions from set.json"""
    s = open(H + "/pics.py", encoding="utf-8").read(); assert hashlib.sha256(s.encode()).hexdigest().startswith("6e6285ca1baa"), "not the frozen pics.py"
    for a, b in (("CLEAR = [", "SET = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), \"set.json\"))); P = [(n, g, tuple(w)) for n, g, w, q in SET]; QS = [x[3] for x in SET]\nCLEAR = ["), ("lambda g=g: ask(g))", "lambda g=g, i=i: ask(g, QS[i]))"),
                 ("order = [0, None, 1, 2, 3, 0]", "order = [0, None] + [k for i in range(1, len(P)) for k in ([i, None] if i % 6 == 0 else [i])]"), ("ask(P[i][1] if i is not None else None)", "ask(P[i][1], QS[i]) if i is not None else ask(None)")):
        assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
    open(H + "/pics_many.py", "w", encoding="utf-8").write(s)


def run(k, tag):
    o = "%s/run%d_%s" % (RES, k, tag.rsplit("-", 1)[1]); os.makedirs(o, exist_ok=True); b = os.path.dirname(glob.glob("%s/%s/**/llama-server" % (W, tag), recursive=True)[0]); t = time.time()
    r = subprocess.run([sys.executable, "-u", H + "/pics_many.py", "q4s_" + tag, b, *MODEL, o, "--cpu-moe"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=dict(os.environ, PARTS="seq", PYTHONUTF8="1")).stdout; open(o + "/pics.txt", "w").write(r)
    log("RUN %d %s %.0f s, last line: %s" % (k, tag, time.time() - t, r.strip().splitlines()[-1][:200] if r.strip() else "-")); v = read(o); return v


def read(o):
    q = {}
    for n, m in re.findall(r"^PICS \S+ seq, (.*?) \(request \d+\): .*?moved ([\d.]+) ", open(o + "/pics.txt").read(), re.M): q[n] = float(m)
    f = glob.glob(o + "/pics_*/seq.json")
    if not f or set(q) != set(NAMES): return None
    ref, got = json.load(open(f[0])); got = got[:1] + got[2:]; pic = []   # leave the text chats out
    order = [0, None] + [k for i in range(1, len(S)) for k in ([i, None] if i % 6 == 0 else [i])]; ref2, got2 = json.load(open(f[0])); g = {i: x for i, x in zip(order, got2) if i is not None}
    for i, (n, _, w, _) in enumerate(S): pic.append({"name": n, "moved": q[n], "fresh": ref2[i]["text"], "seq": g[i]["text"], "ok": [right(ref2[i]["text"], w), right(g[i]["text"], w)], "top": [ref2[i]["top"], g[i]["top"]]})
    return pic


def wilcoxon(d):
    """one-sided signed-rank test (ties, zeros left out): p for 'the differences are not above 0'"""
    d = [x for x in d if x]; n = len(d)
    if not n: return 1.0
    a = sorted(d, key=abs); r = 0.0; tie = 0.0; i = 0
    while i < n:
        j = i
        while j < n and abs(abs(a[j]) - abs(a[i])) < 1e-12: j += 1
        r += (i + 1 + j) / 2 * sum(x > 0 for x in a[i:j]); tie += (j - i) ** 3 - (j - i); i = j
    s = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - tie / 48) or 1e-9; return 0.5 * math.erfc((r - n * (n + 1) / 4 - 0.5) / s / math.sqrt(2))


def judge(o1, n1, n2, o2):
    if not all((o1, n1, n2, o2)): return "VOID: a run is not complete: %s" % [bool(x) for x in (o1, n1, n2, o2)]
    bad = []; note = []; wr = lambda R: [(x["name"], ("fresh", "seq")[k], x[("fresh", "seq")[k]][:80]) for x in R for k in (0, 1) if not x["ok"][k]]; w = {n: wr(R) for n, R in (("old 1", o1), ("new 1", n1), ("new 2", n2), ("old 2", o2))}
    for n, x in w.items(): print("WRONG %s: %d %s" % (n, len(x), x))
    if len(w["new 1"]) > len(w["old 1"]): bad.append("(a) %d wrong answers against %d" % (len(w["new 1"]), len(w["old 1"])))
    twice = [(a["name"], ("fresh", "seq")[k]) for a, b, c in zip(o1, n1, n2) for k in (0, 1) if a["ok"][k] and not b["ok"][k] and not c["ok"][k]]
    if twice: bad.append("(a) read wrong twice by the new package only: %s" % twice)
    d = [b["moved"] - a["moved"] for a, b in zip(o1, n1)]; p = wilcoxon(d); m = st.median(d); q = lambda R: "median %.3f, largest %.3f, above 0.3: %d" % (st.median(x["moved"] for x in R), max(x["moved"] for x in R), sum(x["moved"] > 0.3 for x in R))
    for n, R in (("old 1", o1), ("old 2", o2), ("new 1", n1), ("new 2", n2)): print("MOVED %s: %s" % (n, q(R)))
    print("PAIRED new 1 - old 1: median difference %+.4f, new larger in %d of %d, one-sided Wilcoxon p = %.4f" % (m, sum(x > 0 for x in d), len(d), p))
    e = [b["moved"] - a["moved"] for a, b in zip(o1, o2)]; print("INFO spread of the old package, run 2 - run 1: median %+.4f, largest %.3f, same probabilities to the last bit in %d of %d pictures, p = %.4f" % (st.median(e), max(map(abs, e)), sum(a["top"] == b["top"] for a, b in zip(o1, o2)), len(e), wilcoxon(e)))
    e = [b["moved"] - a["moved"] for a, b in zip(n1, n2)]; print("INFO spread of the new package, run 2 - run 1: median %+.4f, largest %.3f, same to the last bit in %d of %d" % (st.median(e), max(map(abs, e)), sum(a["top"] == b["top"] for a, b in zip(n1, n2)), len(e)))
    for a, b, c, f in zip(o1, n1, n2, o2): print("INFO %-42s old %.3f %.3f | new %.3f %.3f | %s | %s" % (a["name"], a["moved"], f["moved"], b["moved"], c["moved"], a["seq"][:60].replace("\n", " "), b["seq"][:60].replace("\n", " ")))
    if p < 0.05:
        if m < 0.05 and not bad: note.append("p %.4f, but the median difference is %+.4f, under 0.05" % (p, m))
        else: bad.append("(b) p %.4f, median difference %+.4f" % (p, m))
    return "STOP: " + "; ".join(bad) if bad else "PASS" + ("; note: " + "; ".join(note) if note else "")


def selftest():
    import random; g = random.Random(2); mk = lambda f=lambda: g.random() * 0.2, w=(): [{"name": n, "moved": f(), "fresh": "x", "seq": "y", "ok": [True, i not in w], "top": 0} for i, n in enumerate(NAMES)]; base = mk(); add = lambda z, w=(): [dict(x, moved=x["moved"] + z + g.random() * 0.01, ok=[True, i not in w]) for i, x in enumerate(base)]
    c = [(judge(base, mk(), mk(), mk()), "PASS"), (judge(base, add(0.01), add(0), mk()), "PASS; note"), (judge(base, add(0.08), add(0), mk()), "STOP: (b)"), (judge(base, mk(w=(3,)), mk(), mk()), "STOP: (a) 1"), (judge(mk(w=(5,)), mk(w=(3,)), mk(w=(3,)), mk()), "STOP: (a) read"), (judge(base, None, mk(), mk()), "VOID")]; ok = all(a.startswith(b) for a, b in c); print("SELFTEST", [a for a, _ in c], "ok" if ok else "BAD"); return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv: instrument(); sys.exit(not selftest())
    print(open(H + "/LIMITS.txt").read()); instrument(); os.makedirs(RES, exist_ok=True)
    for t in (OLD, NEW):
        f = W + "/p.tgz"; urllib.request.urlretrieve("https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-linux-x64-vulkan.tar.gz" % (t, t), f); os.makedirs(W + "/" + t, exist_ok=True); tarfile.open(f).extractall(W + "/" + t); log("package", t, hashlib.sha256(open(f, "rb").read()).hexdigest()); os.remove(f)
    from huggingface_hub import hf_hub_download as dl
    P = [dl("unsloth/Qwen4-35B-A3B-GGUF", x, local_dir=W + "/m/q4s") for x in ["UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-0000%d-of-00002.gguf" % i for i in (1, 2)] + ["mmproj-F16.gguf"]]; MODEL = [P[0], P[2]]; log("model here")
    o1, n1 = run(1, OLD), run(1, NEW); n2, o2 = run(2, NEW), run(2, OLD); v = judge(o1, n1, n2, o2); print("VERDICT VKQ4PICS", v, flush=True); open(RES + "/VERDICT.txt", "w").write(v + "\n"); print("==== MANY OVER", flush=True)
