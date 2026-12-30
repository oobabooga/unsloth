"""pics2_run.py NAME BIN MODELDIR OUT KIND (state.py's environment, B2 = ggml-org, B3 = 5be9c23): 36 pictures x 2 questions, every request in the state of a first one (K/V emptied), each build against the processor."""
import os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); exec(open(H + "/state.py", encoding="utf-8").read()); D1 = D
Q1 = "Which colour does the shape in this picture have? Answer with one word."
todo = [("%s %s %d %s" % (c, s, r, "colour" if q == Q1 else "open"), ns["png"]([(s, x, 256, r, C[c])]), q, c, s if q == Q else c) for c in C for s in ("circle", "square", "triangle") for r, x in ((160, 384), (70, 200)) for q in (Q, Q1)]; REQ = [x[:3] for x in todo]
Z = "POISON_MEM=0x00"; OFF = "LLAMA_QSA_ALLFIT_BYPASS=0"; B2, B3 = os.environ.get("B2"), os.environ.get("B3")
def kld(a, b):
    """mean KLD over the positions of the common path (top 20 and the rest as one)"""
    best = lambda d: max(d, key=d.get); out = []
    for p, q in zip(a, b):
        lo = min(q.values()); s = 0; rp = 1.0; rq = 1.0
        for t, l in p.items(): x = math.exp(l); y = math.exp(q.get(t, lo)); s += x * (l - q.get(t, lo)); rp -= x; rq -= y
        out.append(max(s + (max(rp, 1e-9) * math.log(max(rp, 1e-9) / max(rq, 1e-9))), 0.0))
        if best(p) != best(q): break
    return sum(out) / len(out)
ARMS2 = [("cpu", D1, Z, (), 0), ("cpu ub 128", D1, Z, ("-ub", "128", "-b", "128"), 0), ("cpu lists", D1, Z + " " + OFF, (), 0), ("cpu again", D1, "POISON_MEM=0xbc", (), 0), ("ours", D1, Z, (), 1), ("ours leftovers", D1, "", (), 1), ("ours negative", D1, "POISON_MEM=0xbc", (), 1), ("ours lists", D1, Z + " " + OFF, (), 1), ("ours coopmat off", D1, Z + " GGML_VK_DISABLE_COOPMAT=1", (), 1), ("ours fusion off", D1, Z + " GGML_VK_DISABLE_FUSION=1", (), 1), ("ours fa off", D1, Z, ("-fa", "off"), 1), ("ggml-org", B2, Z, (), 1), ("5be9c23", B3, Z, (), 1), ("5be9c23 lists", B3, Z + " " + OFF, (), 1), ("ours enc cpu", D1, Z, ("--no-mmproj-offload",), 1), ("lists enc cpu", D1, Z + " " + OFF, ("--no-mmproj-offload",), 1), ("neg enc cpu", D1, "POISON_MEM=0xbc", ("--no-mmproj-offload",), 1)] + [("ours limit %d%s" % (n, t), D1, z + " LLAMA_QSA_ALLFIT_MAX_TOKENS=%d" % n, (), 1) for n in (64, 32) for t, z in (("", Z), (" negative", "POISON_MEM=0xbc"))]
only = [x for x in os.environ.get("P_ONLY", "").replace("_", " ").split(",") if x]; ARMS2 = [x for x in ARMS2 if (x[0] in only if only else "limit" not in x[0])]
G = {}
for name, d, env, args, gpu in ARMS2:
    if not d or (KIND != "vulkan" and "coopmat" in name): continue
    D = d; r = run("q4c", "P_" + name.replace(" ", "_"), REQ, args, pre(env), bool(gpu)); D = D1
    if not r: continue
    G[name] = r; ref = G.get("cpu")
    if not ref: print("NO REFERENCE", flush=True); break
    bad = [x[0] for x, a in zip(todo, r) if check(a[1], x[3], x[4]) == "WRONG"]; k = [kld(a[2], b[2]) for a, b in zip(ref, r)]; f = [far(a[2], b[2]) for a, b in zip(ref, r)]; n = len(k); m = sum(k) / n; se = (sum((x - m) ** 2 for x in k) / n / (n - 1)) ** 0.5; same = sum(a[2] == b[2] for a, b in zip(G.get("ggml-org", ref), r))
    print("PICS2 %-17s KLD to the processor mean %.4f (+- %.4f) median %.4f largest %.3f | moved share mean %.3f | equal to %s to the last bit %d of %d | wrong names %d %s" % (name, m, se, sorted(k)[n // 2], max(k), sum(f) / n, "ggml-org" if "ggml-org" in G else "processor", same, n, len(bad), bad), flush=True)
if os.environ.get("SPEED"):
    for k in range(6): print("DECIDE q4c limit 64, fresh %d: %s" % (k + 1, col(run("q4c", "D64_%d" % k, [A], (), "LLAMA_QSA_ALLFIT_MAX_TOKENS=64"))), flush=True)
    r = run("q4c", "R64", REP, (), "LLAMA_QSA_ALLFIT_MAX_TOKENS=64"); show("q4c", "limit 64", r); r = run("q4c", "R0", REP, (), OFF); show("q4c", "lists", r)
    B = D1 + "/llama-bench"
    for rnd in range(3):
        for tag, e in (("today", {}), ("lists always", {"LLAMA_QSA_ALLFIT_BYPASS": "0"}), ("limit 64", {"LLAMA_QSA_ALLFIT_MAX_TOKENS": "64"}), ("coopmat off", {"GGML_VK_DISABLE_COOPMAT": "1"})):
            p = subprocess.run([B, "-m", MD + "/" + MODELS["q4c"][0], "-ngl", "99", "-fa", "1", "-ub", "2048", "-b", "2048", "-p", "512,1024", "-n", "128", "-d", "0,1500", "-r", "2", "-o", "jsonl"], capture_output=True, text=True, env={**{k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}, "LD_LIBRARY_PATH": D1, **e}, cwd=D1)
            print("BENCH round %d %-13s " % (rnd + 1, tag) + " | ".join("p%d n%d after %d: %.1f" % (j["n_prompt"], j["n_gen"], j["n_depth"], j["avg_ts"]) for j in map(json.loads, (l for l in p.stdout.splitlines() if l.startswith("{")))) + (" rc %d %s" % (p.returncode, p.stderr[-200:]) if p.returncode else ""), flush=True)
SW = [] if os.environ.get("SPEED") else """GGML_VK_DISABLE_MOE_FUSION=1 GGML_VK_QK_RMS_PAIR=0 GGML_VK_SHEXP_GATE_ADD=0 GGML_VK_HC_POST_NORM=0 GGML_VK_HC_UP_PRE=0 GGML_VK_HC_DOWN_SILU=0 GGML_VK_SITU=0 GGML_VK_IQ4_NL_MMV=0 GGML_VK_DISABLE_FA_MASK_CHECK=1 GGML_VK_GDN_PENDING=0 GGML_VK_GDN_BETA_GATE=0 GGML_VK_DIRECT_HOST_WRITE=0 LLAMA_KQ_MASK_FAST=0 LLAMA_QSA_POOL_INPLACE=0 LLAMA_QSA_SELECT_LATE=0 LLAMA_QSA_VIEW=0 LLAMA_QSA_ALLFIT_BYPASS=0 GGML_SCHED_INPUT_BATCH=0 GGML_SCHED_EARLY_FA_MASK=0 LLAMA_QWEN4_HC_NORM_DEVICE=0 GGML_VK_DISABLE_FA_FLIP=1""".split() if KIND == "vulkan" else []
if SW:
    base = run("q4c", "S_base", [A]); D = B2; org = run("q4c", "S_org", [A]); D = D1
    for s in SW:
        r = run("q4c", "S_" + s.split("=")[0], [A], (), s)
        if r: print("SWITCH %-34s %s | %s" % (s, "same as without" if r[0][2] == base[0][2] else "= ggml-org" if r[0][2] == org[0][2] else "other", col(r)), flush=True)
print("PICS2 OVER", flush=True)
