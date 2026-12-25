#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""own915.py WORK FIRST LAST | judge DIR... : accuracy of Gemma-4-26B on gfx1151 with the public llama.cpp pull request 915, on chat histories that hold the model's own replies. Rule: LIMIT.txt."""
import array, concurrent.futures as cf, glob, json, os, random, statistics as st, subprocess, sys, tarfile, time, traceback, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); NP, ND, T = int(os.environ.get("KLM_NP", 4096)), int(os.environ.get("KLM_ND", 256)), int(os.environ.get("OWN_T", 32768)); PORT = 18493; NT = int(os.environ.get("OWN_N", 24))
TOPIC = ["the history of lighthouses", "how a small bakery is run", "the biology of octopuses", "building a personal finance tracker in Python", "the French Revolution", "planning a walking tour through Scotland", "how electric motors work", "teaching children to read", "the life of Marie Curie", "writing a chess program in C++", "growing vegetables on a balcony", "the economics of shipping",
         "restoring an old wooden boat", "designing a database for a library", "sleep and memory", "the Silk Road", "making films with a small budget", "volcanoes and plate tectonics", "learning to play the piano as an adult", "a web shop written with TypeScript", "the ethics of zoos", "running a first marathon", "medieval castles", "setting up a home network"]
ASK = ["Give me a detailed introduction to %s, about 1,200 words.", "What are the most common misunderstandings about it? Explain each one and why people believe it.", "Now write a long practical example, step by step, with all details.", "Compare three different approaches or views on this, with their strengths and weaknesses.", "Write a dialogue between an expert and a sceptical beginner about it, at least 1,000 words.", "Which mistakes do people make most often, and how do they notice them in time?",
       "Give me a detailed plan for the first four weeks, day by day.", "Explain the part that you find most difficult in more depth, with numbers or code where it helps.", "Write a short story of about 1,200 words that is set in this world.", "How did this look a hundred years ago, and how could it look in fifty years?", "Make a long table of the twenty most important terms, each with a clear definition and an example.", "Answer the ten questions that a journalist would ask about this.",
       "Write a critical essay that argues against what you said so far.", "And now a reply to that essay, point by point.", "Summarise everything so far for a friend who has only five minutes, then expand every point for one who has an hour.", "Which tools, books or places do you recommend, and why exactly these?", "Describe a real problem in this field and work through its solution completely.", "Write a speech of ten minutes about it for a mixed audience.", "What would you change in your first answer now? Rewrite it completely.",
       "Give me a quiz with twenty questions of rising difficulty and full answers.", "Tell me about the people behind it: three portraits of about 400 words each.", "How is this connected with money, law and politics?", "Explain it again from the start to a twelve year old, with pictures in words.", "Write a long letter to somebody who wants to give up on it.", "Collect the open questions that nobody has answered yet and discuss each.", "Describe an ordinary day of a person who does this for a living, hour by hour.",
       "List everything that can go wrong, how likely it is, and what to do then.", "Write a chapter about it for a school book, with exercises.", "Look at it from the point of view of another culture.", "Finish with a long conclusion that ties all our answers together."]


def http(p, d=None, t=1800): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, p), json.dumps(d).encode() if d else None, {"Content-Type": "application/json"}), timeout=t))


def tok(s, special=True): return http("/tokenize", {"content": s, "add_special": special, "parse_special": True})["tokens"]


def history(k, D):
    """history number k: turns until T tokens are there; the token numbers go into a file, the replies are marked"""
    m, n = [], []; r = random.Random(k); q = [ASK[0] % TOPIC[k % len(TOPIC)]] + r.sample(ASK[1:-1], len(ASK) - 2) + [ASK[-1]]; ids = []; txt = []
    for i in range(200):
        m.append({"role": "user", "content": q[i % len(q)]}); p = tok(http("/apply-template", {"messages": m, "chat_template_kwargs": {"enable_thinking": False}})["prompt"])
        j = http("/completion", {"prompt": p, "n_predict": min(2600, max(1, T - len(p))) if T > len(p) else 1, "temperature": 1.0, "top_k": 64, "top_p": 0.95, "min_p": 0, "seed": 1000 * k + i, "cache_prompt": True, "return_tokens": True}); ids = p + j["tokens"]; m.append({"role": "assistant", "content": j["content"]}); n.append(len(j["tokens"]))
        if len(ids) >= T: break
    a, b, w = tok("<|turn>", False), tok("<turn|>", False), tok("model", False); assert len(a) == len(b) == 1, (a, b)
    ids = ids[:T]; mark = [0] * T; first = T + 1; own = False   # first = place of the first reply token of this turn (after "<|turn>model" and the line break)
    for i, t in enumerate(ids):
        if t == a[0]: own = ids[i + 1:i + 1 + len(w)] == w; first = i + len(w) + 2
        if own and i >= first: mark[i] = 1
        if t == b[0]: own = False
    if len(p) < T:   # what the template itself puts in front of the last reply is not a reply
        h = max(i for i, t in enumerate(ids[:len(p)]) if t == a[0]); mark[h:len(p)] = [0] * (len(p) - h)
    f = "%s/h%02d" % (D, k); array.array("i", ids).tofile(open(f + ".ids", "wb")); json.dump({"mark": mark, "turns": n, "chat": m}, open(f + ".json", "w")); open(f + ".plan", "w").write("%d %s.ids 1\n" % (T, f)); return f, n, sum(mark[-NP - ND:])


def judge(DD):
    X = {}; mk = {}
    for d in DD:
        for f in glob.glob(d + "/**/h[0-9][0-9].json", recursive=True): mk[os.path.basename(f)[:3]] = json.load(open(f))["mark"]
        for f in glob.glob(d + "/**/own_*.txt", recursive=True):
            for l in open(f):
                q = l.split()
                if len(q) == 12 and q[0] == "P": X.setdefault((q[1], q[2], os.path.basename(q[4])[:3]), {})[int(q[7])] = (float(q[8]), float(q[11]), int(q[6]))
    N = sorted(k for k in mk if all(len(X.get(z + (k,), {})) == NP + ND for z in (("cpu", "x"), ("cpu", "pin"), ("cpu", "ctl")))); S = {k: [p for p in sorted(X["cpu", "x", k]) if p + 1 < T and mk[k][p + 1]] for k in N}
    print("%d complete histories, %d scored reply tokens (%d to %d per history)" % (len(N), sum(map(len, S.values())), min(map(len, S.values()), default=0), max(map(len, S.values()), default=0)))
    if len(N) < 2: print("OWN915 VERDICT: VOID"); return
    def mean(r, a, i, part=None): return [st.mean([X[r, a, k][p][i] for p in S[k] if part is None or X[r, a, k][p][2] == part] or [0]) for k in N]
    def rng(d): r = random.Random(1); b = sorted(st.mean(r.choices(d, k=len(d))) for _ in range(20000)); return "%+.6f (95 percent range %+.6f to %+.6f), larger in %d of %d" % (st.mean(d), b[499], b[19499], sum(x > 0 for x in d), len(d))
    kl = {a: st.mean(mean("cpu", a, 0)) for a in ("x", "pin", "ctl")}; nl = {a: mean("cpu", a, 1) for a in ("x", "pin", "ctl")}; d = {a: [u - v for u, v in zip(nl[a], nl["x"])] for a in ("pin", "ctl")}
    print("KL to the CPU: x %.6f, pin %.6f, ctl %.6f | NLL of the replies: x %.5f, pin %.5f, ctl %.5f" % (*kl.values(), *(st.mean(v) for v in nl.values())))
    for a in ("pin", "ctl"): print("NLL %s minus x: %s" % (a, rng(d[a]))); print("KL to the CPU, %s minus x: %s" % (a, rng([u - v for u, v in zip(mean("cpu", a, 0), mean("cpu", "x", 0))])))
    for a in ("pin", "ctl"):
        for pt, nm in ((0, "prompt"), (1, "one by one")): print("  info %s %s: NLL minus x %+.6f, KL to the CPU %.6f (x %.6f)" % (a, nm, st.mean(mean("cpu", a, 1, pt)) - st.mean(mean("cpu", "x", 1, pt)), st.mean(mean("cpu", a, 0, pt)), st.mean(mean("cpu", "x", 0, pt))))
        if all(("x", a, k) in X for k in N): print("  info KL of %s against x: %.6f" % (a, st.mean(mean("x", a, 0))))
    v = [] if len(N) >= NT else ["%d of %d histories" % (len(N), NT)]
    if all(X["cpu", "x", k][p] == X["cpu", "pin", k][p] for k in N for p in S[k]): v.append("pin and x equal")
    c = (st.mean(d["pin"]) <= .002, kl["pin"] <= 1.5 * kl["ctl"]); print("OWN915 VERDICT:", "VOID %s" % v if v else "PASS" if all(c) else "FAIL: off by default in the next set", "| NLL %+.6f, limit +0.002: %s | KL %.6f, limit %.6f: %s" % (st.mean(d["pin"]), c[0], kl["pin"], 1.5 * kl["ctl"], c[1]))


def main():
    import fix6 as F
    O, W, V, void, log = F.O, F.W, F.V, F.void, F.log; a0, a1 = map(int, sys.argv[2:4]); t0 = time.time(); [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m", "bins")]; B = F.B; vn = "app-%s-linux-x64-vulkan.tar.gz" % B
    L = [f for f in F.F if f[1] != "a.tgz"] + [(F.HF + u + n, n, s) for u, n, s in F.M["g26"][:1]] + [(F.REL % B + vn, "v.tgz", "110a883d2a2b970fe82e4893d5f83b9cd0f8c150f204fd7a0290e908ade37be2")]
    with cf.ThreadPoolExecutor(5) as e: R = list(e.map(lambda f: V.fetch(f[0], F.P(f[1]), f[2]), L))
    [log(*x) for x in R]; assert all(x[0] for x in R), "download"; M = F.P("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"); vd = os.path.join(W, "bins", "vk"); tarfile.open(F.P("v.tgz")).extractall(vd); vd = os.path.dirname(glob.glob(vd + "/**/llama-server", recursive=True)[0]); n = a1 - a0 + 1
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(LD_LIBRARY_PATH=vd, VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/radeon_icd.json"); lf = O + "/srv_vulkan.log"
    dv = subprocess.run([vd + "/llama-server", "--list-devices"], capture_output=True, text=True, errors="replace", env=e, timeout=120); dv = dv.stdout + dv.stderr; log("devices", dv[-600:]); assert "Vulkan0" in dv and "llvmpipe" not in dv, "no Radeon under Vulkan"
    p = subprocess.Popen([vd + "/llama-server", "--verbosity", "4", "-m", M, "--parallel", str(n), "-c", str(n * (T + 4096)), "--flash-attn", "on", "--no-context-shift", "-ngl", "99", "--fit", "off", "--jinja", "--cache-ram", "0", "--host", "127.0.0.1", "--port", str(PORT)], stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=e)
    try:
        for _ in range(600):
            assert p.poll() is None, open(lf, errors="replace").read()[-600:]
            try:
                if http("/health", t=3).get("status") == "ok": break
            except Exception: time.sleep(0.5)  # noqa: BLE001
        with cf.ThreadPoolExecutor(n) as ex: Q = list(ex.map(lambda k: history(k, O), range(a0, a1 + 1)))
        [log("history", os.path.basename(f), "turns", t, "scored reply tokens", c) for f, t, c in Q]
    finally: p.kill(); p.wait()
    d = os.path.join(W, "bins", "r15"); tarfile.open(F.P("b.tgz")).extractall(d); bins = {"r15": d}; F.build(bins); assert not void, void; S = glob.glob(W + "/src/*/include/llama.h")[0][:-16]
    for b in ("x", "pin"): r = subprocess.run(["g++", "-O2", "-std=c++17", H + "/klm.cpp", "-I" + S + "/include", "-I" + S + "/ggml/include", "-L" + bins[b], "-lllama", "-lggml", "-lggml-base", "-lpthread", "-Wl,-rpath,$ORIGIN", "-Wl,-rpath-link," + bins[b], "-o", bins[b] + "/klm"], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-1500:]
    out = open(O + "/own_%02d.txt" % a0, "w")
    def go(b, mode, f, ref, ub, tag, cpu):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(F.PL["g26"]["env"], LD_LIBRARY_PATH=bins[b], KLM_TH="16", KLM_NP=str(NP), KLM_ND=str(ND)); cpu and e.update(KLM_CPU="1"); r = subprocess.run([bins[b] + "/klm", mode, M, f + ".plan", ref, "1", str(ub), tag], capture_output=True, text=True, errors="replace", env=e, timeout=2400); assert r.returncode == 0 and "DONE" in r.stdout, r.stderr[-900:]; log(tag, os.path.basename(f), [l for l in r.stderr.splitlines() if l.startswith("KLM")][-1:]); return r.stdout
    for f, _, _ in Q:
        if time.time() - t0 > 150 * 60: log("no time for", f); void.append("time"); break
        for rn, ub, cpu, arms in (("cpu", 512, True, (("x", "x", 1120), ("pin", "pin", 1120), ("ctl", "x", 512))), ("x", 1120, False, (("pin", "pin", 1120), ("ctl", "x", 512)))):
            ref = W + "/ref.bin"; go("x", "ref", f, ref, ub, "ref_" + rn, cpu)
            for a, b, u in arms: out.write("".join("P %s %s\n" % (rn, l[2:]) for l in go(b, "arm", f, ref, u, a, False).splitlines() if l.startswith("P "))); out.flush()
            os.remove(ref)
    out.close(); judge([O])


if __name__ == "__main__":
    if sys.argv[1] == "judge": judge(sys.argv[2:]); sys.exit()
    import fix6 as F
    try: main()
    except Exception: F.void.append("crash"); F.log(traceback.format_exc()[-1800:])  # noqa: BLE001
    open(F.O + "/SUMMARY.md", "w").write("void: %s\n" % F.void)
