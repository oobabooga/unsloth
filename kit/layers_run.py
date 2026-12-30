"""layers_run.py NAME BIN MODELDIR OUT KIND (environment like state.py, plus B2 = ggml-org's folder): where does the first answer part from the later ones, layer by layer; what does an emptied memory cost, what the switch."""
import subprocess, os, sys, re, json
H = os.path.dirname(os.path.abspath(__file__)); exec(open(H + "/state.py", encoding="utf-8").read())
W = os.path.dirname(O) + "/../dumps"; os.makedirs(W, exist_ok=True); D1 = D; VK = KIND == "vulkan"; ref = {}
def rec(m, tag, n, env="", args=(), gpu=True, keep="1,2,5"):
    r = run(m, "L_" + tag, [A] * n, ("--no-warmup", *args), pre("DUMP=%s/%s_%s DUMP_REQ=%s %s" % (W, m, tag, keep, env)), gpu)
    if not r: return
    if tag == "cpu": ref[m] = r[0][2]
    for i, x in enumerate(r): print("ANSWER %s %-10s request %d: %s | to processor %.3f" % (m, tag, i + 1, col([x]), far(ref[m], x[2]) if m in ref else -1), flush=True)
for m in os.environ["L_MODELS"].split(","):
    rec(m, "cpu", 1, gpu=False); rec(m, "cpu256", 1, args=("-ub", "128", "-b", "128"), gpu=False); m.startswith("q4") and rec(m, "cpulists", 1, "LLAMA_QSA_ALLFIT_BYPASS=0", gpu=False); rec(m, "card", 5); pairs = ["card.1:card.2", "card.2:card.5", "cpu.1:card.1", "cpu.1:card.5", "cpu.1:cpu256.1", *(["cpu.1:cpulists.1"] if m.startswith("q4") else [])]
    if VK: rec(m, "nocoop", 2, "GGML_VK_DISABLE_COOPMAT=1"); pairs += ["cpu.1:nocoop.1", "card.1:nocoop.1", "nocoop.1:nocoop.2"]
    rec(m, "zero", 2, "POISON_MEM=0x00"); pairs += ["card.1:zero.2"]
    if m.startswith("q4"): rec(m, "allfitoff", 2, "LLAMA_QSA_ALLFIT_BYPASS=0"); pairs += ["cpu.1:allfitoff.1", "allfitoff.1:allfitoff.2"]
    if os.environ.get("B2"): D = os.environ["B2"]; rec(m, "ggmlorg", 2); D = D1; pairs += ["cpu.1:ggmlorg.1", "allfitoff.1:ggmlorg.1"]
    p = subprocess.run([sys.executable, H + "/layers.py", W, *["%s_%s:%s_%s" % (m, x.split(":")[0], m, x.split(":")[1]) for x in pairs]], capture_output=True, text=True); print(p.stdout + p.stderr[-600:], flush=True)
    for f in os.listdir(W): os.remove(W + "/" + f)
for m in [] if os.environ.get("L_SHORT") else os.environ["L_MODELS"].split(","):
    for c in (8192, 65536, 262144):
        for tag, env in (("off", "DUMP="), ("clear", "POISON_MEM=0x00")):
            t = time.time(); r = run(m, "fill_%s_%d" % (tag, c), [S, S, S, S], ("-c", str(c)), pre(env)); s = open("%s/%s_fill_%s_%d.log" % (O, m, tag, c), errors="replace").read()
            print("FILL %s -c %d %-5s | %s | K/V and state buffers %s MiB | prompt ms %s" % (m, c, tag, " ".join(re.findall(r"POISON.*|one memory fill.*", s)[:1]), "+".join(re.findall(r"(?:KV|RS) buffer size =\s*([\d.]+)", s)), " ".join(re.findall(r"prompt eval time =\s*([\d.]+) ms", s))), flush=True)
B = D + "/llama-bench"
for m in os.environ["L_MODELS"].split(",") if os.path.exists(B) and not os.environ.get("L_SHORT") else []:
    for tag, env in [("base", {}), *([("coopmat off", {"GGML_VK_DISABLE_COOPMAT": "1"})] if VK else []), *([("all-fit off", {"LLAMA_QSA_ALLFIT_BYPASS": "0"})] if m.startswith("q4") else []), ("base again", {})]:
        p = subprocess.run([B, "-m", MD + "/" + MODELS[m][0], "-ngl", "99", "-fa", "1", "-ub", "2048", "-b", "2048", "-p", "512,2048,8192", "-n", "64", "-r", "3", "-o", "jsonl"], capture_output=True, text=True, env={**{k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}, "LD_LIBRARY_PATH": D, **env}, cwd=D)
        for l in p.stdout.splitlines():
            if l.startswith("{"): j = json.loads(l); print("BENCH %s %-12s p%d n%d: %.1f t/s (+- %.1f)" % (m, tag, j["n_prompt"], j["n_gen"], j["avg_ts"], j["stddev_ts"]), flush=True)
        if p.returncode: print("BENCH %s %s rc %d %s" % (m, tag, p.returncode, p.stderr[-300:]), flush=True)
print("LAYERS OVER", flush=True)
