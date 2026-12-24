#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run22.py run CELL BIN MODELS ROUNDS | judge CELL DIR : Qwen4 at the edge where the file just fits, on cards without the expert cache: is Studio's plan with the MTP drafter or main's longer plan without it faster?
Launch lines and environment word for word from Studio's planner (plans22.json), published llama.cpp b13656-mix-852f67f, the card held to the free memory of the plan.
vk9060  RX 9060 XT 16 GB, Vulkan, UD-IQ2_M, 15,600 MiB free:  M = main, 181,248 tokens, 4 slots, no drafter;  O = v0.1.941 and the fix, 116,736, 2 slots, MTP;  N = the plan both versions make at 15,550 MiB: 164,608, 2 slots, MTP, 8-bit K/V (for information)
strix   Radeon 8060S, ROCm, UD-Q3_K_XL, 31,438 MiB free:  M = 244,736 tokens, 4 slots, no drafter;  O = 208,384, 4 slots, MTP;  N = 244,736, 4 slots, MTP (no plan of Studio: does everything fit together?)
ink20   Radeon held to 18,500 MiB (a 20 GB card in use), ROCm, Inkling-2-Mini UD-Q4_K_XL with its DSpark drafter on disk:  M = main, 36,352 tokens, 2 slots, no drafter, whole model on the card;  O = v0.1.941, 187,648, 2 slots, DSpark, experts in RAM with the expert cache. Also 6 short prompts, 3 second turns, 2 x 4K with a reply, and in O two chats that read 40K tokens each at once. It tells main which plan is faster; row 664 (ab527173c84b24fc5) judges it by its own limits: writing >= 0.64, 4K and 8K prompts >= 0.50, lowest free >= 256 MiB.
strixwin  the same three plans with the Windows package (ROCm), without a held pool: both plans leave 5 GB free, and Windows shows other programs' memory differently
M2 = M again (noise). Arms in turns, order rotates. Each start: 5 replies to new questions, a chat over an 8K text (first reply and a second turn), 4 other 8K prompts, 2 x 32K (8,150 and 32,700 tokens of text; the first Strix run had 5,400 to 7,800 and 24,000 to 26,000, so its cost per prompt weighed more). Studio's sampling for Qwen4 (temperature 1.0, top_p 0.95, top_k 20). The same questions for all arms of a round, others in every round.
RULE, written before the first run (o2 r21, 2026-12-24 04:50 PST, from main):
  NEW RULE of main (05:09 PST, after the first Strix run, before every other run): PASS if a whole turn (8K prompt plus 256 new tokens, and 32K plus 256) is not slower than M and writing gains at least 5%. The loss on prompts is reported.
  First rule (04:50), used by the first Strix run only: O comes back on a backend only if it writes at least 5% faster than M (geometric mean over all paired replies, new text and chat after 8K) and neither 8K nor 32K prompts are more than 5% slower. Otherwise main stays as it is.
  VOID: M2 / M off by more than 3% in writing or on a prompt size; context, slots or drafter of a server are not the plan's; free memory at the start more than 32 MiB off the plan; an arm not run in a round.
Forecast: vk9060 O / M writing 1.20 (1.0 to 1.5), prompts 0.95;  strix writing 1.15 (1.0 to 1.3), prompts 0.98."""
import glob, json, os, re, statistics as st, subprocess, sys, threading, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); PORT = int(os.environ.get("RPORT", "18122")); OUT = os.environ.get("LEAN_OUT", "out/run"); A = json.load(open(H + "/plans22.json"))
WR = ["Explain how a jet engine works.", "Write a story about a lighthouse keeper who finds a letter.", "Compare merge sort, quick sort and heap sort.", "Describe the water cycle for a school book.", "Plan a three day trip to Lisbon with a small budget.", "Write a Python class for a bounded queue with tests.", "How does a refrigerator move heat? Go into detail.", "Write a cover letter for a museum guide.", "Explain the causes of the First World War.", "What changes when bread dough rests over night?",
      "Design a REST interface for a library, with examples.", "Explain inflation to a teenager.", "Write a dialogue between two chess players after a draw.", "How do vaccines train the immune system?", "Give a training plan for a first ten kilometre run.", "Explain how a compiler turns source text into machine code.", "Write a scene in a night train.", "How is paper made, from tree to sheet?", "Compare three ways to store energy from solar panels.", "Explain the rules of cricket to a football fan."]
Q8 = ["What are the main points of this text?", "Which claims in this text would you check first, and why?", "Write a short review of this text."]; SH = ["Rewrite this sentence in a friendly tone: the parcel is late and the customer is waiting for an answer.", "What is the difference between a lease and a loan when you buy a car? Answer with one example.", "Give me five names for a small bakery near a river and say why each one fits.", "Translate into German: we would like to move the meeting from Tuesday to Thursday at ten.", "My plant has yellow leaves and wet soil. What should I check first, and what should I not do?", "Write a SQL query that returns the three newest orders of every customer from a table called orders."]
T2 = ["Now write the same as a letter to a friend.", "Continue with an example from daily life.", "Which question does this leave open? Discuss it."]
INK = len(sys.argv) > 2 and sys.argv[2] == "ink20"; SAMP = json.load(open(H + "/samp_ink.json"))
def log(*a): print(time.strftime("[%H:%M:%S]"), *a, flush=True)
def post(p, b):
    q = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, p), data=json.dumps(b).encode(), headers={"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(q, timeout=300))
def used():
    v = g = 0
    for d in glob.glob(os.environ.get("CARDS", "/sys/class/drm/card*/device")):
        try: v += int(open(d + "/mem_info_vram_used").read()); g += int(open(d + "/mem_info_gtt_used").read())
        except (OSError, ValueError): pass
    return v >> 20, g >> 20
def ask(msgs, n, seed, greedy=False):
    b = {"messages": msgs, "max_tokens": n, "seed": seed, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}; w = time.time()
    if greedy: b["temperature"] = 0
    if INK: b.update(SAMP)
    q = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=json.dumps(b).encode(), headers={"Content-Type": "application/json"}); d = json.load(urllib.request.urlopen(q, timeout=1800)); c = d["choices"][0]; t = d["timings"]
    return {"n": t["prompt_n"], "cached": t.get("cache_n", 0), "pp_ms": t["prompt_ms"], "out": t.get("predicted_n"), "dec": t.get("predicted_per_second"), "dr": t.get("draft_n"), "acc": t.get("draft_n_accepted"), "wall": round(time.time() - w, 2), "text": c["message"].get("content") or "", "think": c["message"].get("reasoning_content") or ""}
def session(cell, BIN, MD, arm, r):
    f = "%s/%s_%s_r%d.json" % (OUT, cell, arm, r); lf = f[:-5] + ".log"
    if os.path.exists(f): return
    P = A[cell]["arms"][arm.rstrip("2")]; argv = [a.replace("@MD@", MD).replace("@KIT@", H) for a in P["argv"]]; ctx = int(argv[argv.index("-c") + 1]); env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_", "HF_", "BALLAST"))}; env.update(P["env"]); env["LD_LIBRARY_PATH"] = BIN + ":" + os.environ.get("XLIB", ""); env["PATH"] = BIN + os.pathsep + env.get("PATH", "")
    for k in ("GGML_VK_VISIBLE_DEVICES",):
        if os.environ.get("K_" + k): env[k] = os.environ["K_" + k]
    for a in argv: # files from the page cache, as in Studio's second start
        if a.endswith(".gguf"):
            for g in [a] + ([a.replace("00001-of", "00002-of")] if "00001-of" in a else []):
                with open(g, "rb", 0) as h:
                    while h.read(1 << 24): pass
    T = json.load(open(H + "/prompts.json"))["rounds"]; mix = [t[k] for t in T for k in ("d16k", "pp8k")]; X = {"cell": cell, "arm": arm, "round": r, "err": "", "req": []}; u0 = used(); peak = [0, 0]; stop = threading.Event()
    def watch():
        while not stop.wait(0.1): v, g = used(); peak[0] = max(peak[0], v); peak[1] = max(peak[1], v + g)
    threading.Thread(target=watch, daemon=True).start(); C8 = 25000; U = lambda s: [{"role": "user", "content": s}]; L = "\n\n".join(mix[(r + i) % len(mix)] for i in range(len(mix)))
    with open(lf, "w") as h:
        p = subprocess.Popen([BIN + "/llama-server" + (".exe" if os.name == "nt" else ""), *argv, "--host", "127.0.0.1", "--port", str(PORT)], stdout=h, stderr=subprocess.STDOUT, env=env)
        try:
            for _ in range(1800):
                if p.poll() is not None: raise RuntimeError("server ended, rc %s" % p.returncode)
                try:
                    if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2))["status"] == "ok": break
                except Exception: time.sleep(0.5)
            else: raise RuntimeError("no start")
            TK = post("/tokenize", {"content": L * 2})["tokens"]
            def cut(n, off): # exactly n tokens of the text from token off on
                return post("/detokenize", {"tokens": TK[off:off + n]})["content"]
            def cell_(kind, nm, *a, **k): v = ask(*a, **k); v.update(kind=kind, cell=nm); X["req"].append(v); return v
            ask(U("Warm up. " + L[-12000:]), 48, 1); ask(U("Say hello."), 48, 1)
            if cell == "ink20":
                for i in range(6): cell_("short", "s%d" % i, U("Note %d%d. " % (r, i) + SH[i]), 1, 300 + r)
                for i in range(3): a = U("Case %d%d. " % (r, i) + SH[i]); v = ask(a, 96, 310 + r); cell_("turn 2", "t%d" % i, a + [{"role": "assistant", "content": v["text"] or "Yes."}] + U("Thanks. " + SH[i + 3]), 64, 320 + r)
                for i in range(2): v = cell_("4K", "f%d" % i, U("Page %d-%d.\n\n%s\n\nContinue the text." % (r, i, cut(4050, 6000 * i + 1900 * r))), 256, 330 + r); X["req"].append(dict(v, kind="after 4K"))
            for i in range(5): cell_("write", "w%d" % i, U(WR[(5 * (r - 1) + i) % len(WR)]), 384, 100 * r + i)
            a = U("Text %d.\n\n%s\n\n%s" % (r, cut(8150, 700 * r), Q8[r % 3])); v = cell_("chat 8K", "c0", a, 384, 200 + r); X["req"].append(dict(v, kind="8K", cell="p0"))
            cell_("chat 8K", "c1", a + [{"role": "assistant", "content": (v["text"] or "I read it.")[:1500]}] + U(T2[r % 3]), 384, 210 + r)
            for i in range(1, 5): cell_("8K", "p%d" % i, U("Paper %d-%d.\n\n%s\n\nWhat is it about?" % (r, i, cut(8150, 11000 * i + 700 * r))), 2, 220 + r)
            for i in range(2): v = cell_("32K", "q%d" % i, U("Book %d-%d.\n\n%s\n\nWhat is it about?" % (r, i, cut(32700, 40000 * i + 1300 * r))), 256 if i == 0 else 2, 230 + r); X["req"] += [dict(v, kind="after 32K")] if i == 0 else []
            if cell == "ink20" and ctx > 100000: # a filled context
                import concurrent.futures as cf
                with cf.ThreadPoolExecutor(2) as ex: X["req"] += [dict(v, kind="two long", cell="z%d" % i) for i, v in enumerate(ex.map(lambda i: ask(U("Twin %d-%d.\n\n" % (r, i) + cut(40000, 45000 * i + 500 * r)), 64, 340 + r), range(2)))]
        except Exception as z: X["err"] = repr(z)[:300]
        finally:
            stop.set(); p.terminate()
            try: p.wait(60)
            except Exception: p.kill()
    G = open(lf, errors="replace").read(); X["u0"], X["peak"] = u0, peak; X["took"] = [peak[0] - u0[0], peak[1] - sum(u0)]
    X["ctx"] = [int(x) for x in re.findall(r"llama_context: n_ctx\s*= (\d+)", G)[:1]]; X["seq"] = [int(x) for x in re.findall(r"llama_context: n_seq_max\s*= (\d+)", G)[:1]]; X["free"] = [int(x) for x in re.findall(r"using device %s [^\n]*?- (\d+) MiB free" % A[cell]["dev"], G)[:1]]
    X["buf"] = [re.sub(r"\s+", " ", x) for x in re.findall(r"((?:Vulkan0|Vulkan_Host|ROCm0|ROCm_Host|CPU[A-Za-z_]*)\s+(?:model|KV|RS|compute|output)\s+buffer size\s*=\s*[\d.]+ MiB)", G)]; X["fit"] = re.findall(r"[^\n]*(?:common_fit|fit_params|n_cpu_moe|overflow)[^\n]*", G)[-6:]; X["bad"] = re.findall(r"[^\n]*(?:out of memory|failed to alloc|ErrorOutOfDeviceMemory|unable to alloc|growth failed)[^\n]*", G)[:3]; X["projected"] = re.findall(r"projected to use (\d+) MiB of device memory vs\. (\d+) MiB", G)[:1]; X["cache"] = re.findall(r"cache budget (\d+) MiB", G)[-1:]
    json.dump(X, open(f, "w"), indent=1); md = lambda k, y: round(st.median([q[y] for q in X["req"] if q["kind"] == k] or [0]), 1); ds = [(q["dr"], q["acc"] or 0) for q in X["req"] if q.get("dr")]
    log(cell, arm, r, "write", md("write", "dec"), "chat 8K", md("chat 8K", "dec"), "8K ms", md("8K", "pp_ms"), "32K ms", md("32K", "pp_ms"), "free", X["free"], "took", X["took"], "accepted", round(sum(b for _, b in ds) / max(1, sum(a for a, _ in ds)), 2), X["err"], X["bad"][:1])
def judge(cell, d):
    S = {}
    for f in glob.glob("%s/%s_*_r*.json" % (d, cell)): x = json.load(open(f)); S[x["arm"], x["round"]] = x
    fail = float(A[cell]["free"]); out = {}; rounds = sorted({r for _, r in S}); void = []
    def ratio(arm, kinds):
        v = []
        for r in rounds:
            if (arm, r) in S and ("M", r) in S:
                b = {(q["kind"], q["cell"]): q for q in S["M", r]["req"]}
                for q in S[arm, r]["req"]:
                    y = b.get((q["kind"], q["cell"]))
                    if q["kind"] in kinds and y: v.append(q["dec"] / y["dec"] if kinds[0] not in ("short", "turn 2", "4K", "8K", "32K") else y["pp_ms"] / y["n"] * q["n"] / q["pp_ms"])
        return round(st.geometric_mean(v), 3) if v else None
    for arm in sorted({a for a, _ in S}):
        x = [s for (a, _), s in S.items() if a == arm]; m = lambda k, y: round(st.median([q[y] for s in x for q in s["req"] if q["kind"] == k] or [0]), 1); ds = [(q["dr"], q["acc"]) for s in x for q in s["req"] if q.get("dr")]
        out[arm] = dict(starts=len(x), write=m("write", "dec"), chat8K=m("chat 8K", "dec"), ms8K=m("8K", "pp_ms"), ms32K=m("32K", "pp_ms"), lowest_free=min(s["free"][0] - s["took"][0 if not cell.startswith("strix") else 1] for s in x if s["free"]) if any(s["free"] for s in x) else None, accepted=round(sum(b for _, b in ds) / max(1, sum(a for a, _ in ds)), 3), ctx=x[0]["ctx"], slots=x[0]["seq"], buffers=x[0]["buf"][:12], projected=x[0].get("projected"))
        if arm != "M": out[arm]["against_M"] = {k: ratio(arm, v) for k, v in (("writing, all", ("write", "chat 8K")), ("new text", ("write",)), ("chat after 8K", ("chat 8K",)), ("8K", ("8K",)), ("32K", ("32K",)), ("after 4K", ("after 4K",)), ("4K", ("4K",)), ("short", ("short",)), ("turn 2", ("turn 2",))) if ratio(arm, v)}
        out[arm]["ms"] = {k: m(k, "pp_ms") for k in ("short", "turn 2", "4K", "two long") if m(k, "pp_ms")}; out[arm]["after4K"] = m("after 4K", "dec")
        P = A[cell]["arms"][arm.rstrip("2")]["argv"]; want = int(P[P.index("-c") + 1]), int(P[P.index("--parallel") + 1])
        for s in x:
            w = "%s r%d " % (arm, s["round"])
            if s["err"] or s["bad"]: void.append(w + s["err"] + str(s["bad"][:1]))
            if not s["ctx"] or abs(s["ctx"][0] - want[0]) > 256 or s["seq"] != [want[1]]: void.append(w + "context %s slots %s" % (s["ctx"], s["seq"]))
            if fail and not s["free"] or fail and abs(s["free"][0] - fail) > 32: void.append(w + "free %s, plan %d" % (s["free"], fail))
            model = any(z in P for z in ("draft-mtp", "draft-dspark"))
            if (model or "ngram-mod" not in P) and model != any(q.get("dr") for q in s["req"]): void.append(w + "drafter does not match the plan")
    for a in ("M", "M2", "O"):
        if out.get(a, {}).get("starts") != len(rounds): void.append("%s has %s of %d starts" % (a, out.get(a, {}).get("starts"), len(rounds)))
    def turn(arm, k): # seconds for the prompt and 256 new tokens, median over the rounds
        v = []
        for r in rounds:
            q = S[arm, r]["req"] if (arm, r) in S else []; pp = [z["pp_ms"] for z in q if z["kind"] == k]; d = [z["dec"] for z in q if z["kind"] == "after " + k] or [z["dec"] for z in q if z["kind"] == "chat 8K"]
            if pp and d: v.append(st.median(pp) / 1e3 + 256 / st.median(d))
        return round(st.median(v), 2) if v else None
    for arm in out: out[arm]["turn_s"] = {k: turn(arm, k) for k in ("8K", "32K")}
    n = out.get("M2", {}).get("against_M", {}); o = out.get("O", {}).get("against_M", {})
    if any(abs((n.get(k) or 9) - 1) > 0.03 for k in ("writing, all", "8K", "32K") if n.get(k) or k != "32K"): void.append("noise %s" % n)
    v = "VOID" if void else "DRAFTER BACK" if o["writing, all"] >= 1.05 and all(out["O"]["turn_s"][k] <= out["M"]["turn_s"][k] for k in ("8K", "32K") if out["M"]["turn_s"][k]) else "MAIN STAYS"
    json.dump(dict(verdict=v, void=void, arms=out), open("%s/VERDICT_%s.json" % (d, cell), "w"), indent=1); print("VERDICT", cell, v, "| O against M", o, "| turn, s", {a: x["turn_s"] for a, x in out.items()}, "| noise", n, "| N against M", out.get("N", {}).get("against_M"), "|", "; ".join(void))
    for a, x in out.items(): print("  ", a, json.dumps(x))
if __name__ == "__main__":
    if sys.argv[1] == "judge": judge(sys.argv[2], sys.argv[3]); sys.exit(0)
    _, _, cell, BIN, MD, R = sys.argv; os.makedirs(OUT, exist_ok=True); arms = list(A[cell]["arms"]) + ["M2"]; arms = [a for a in ("M", "O", "N", "M2") if a in arms]
    for r in range(1, int(R) + 1):
        for a in arms[(r - 1) % len(arms):] + arms[:(r - 1) % len(arms)]: session(cell, os.path.abspath(BIN), os.path.abspath(MD), a, r)
        judge(cell, OUT)
