"""speed_run.py NAME BIN MODELDIR OUT KIND: row 1045. Today's all-fit way against lists always (LLAMA_QSA_ALLFIT_BYPASS=0): prompts of 8K and 32K, writing at 0, 1,500 and 8,000 tokens; today against today as the noise."""
import os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); exec(open(H + "/state.py", encoding="utf-8").read()); B = D + "/llama-bench"; R = {}
def idle():
    import glob
    c = [x for x in glob.glob("/sys/class/drm/card*/device") if os.path.exists(x + "/gpu_busy_percent")]; b = []
    for _ in range(20): b.append(max([int(open(x + "/gpu_busy_percent").read()) for x in c] or [-1])); time.sleep(0.05)
    return "busy before it %d %%, %d MiB in use" % (max(b), sum(int(open(x + "/mem_info_%s_used" % k).read()) for x in c for k in ("vram", "gtt")) / 1048576)
def bench(tag, e, rnd, args):
    time.sleep(2); print("BENCH round %d %-13s %s" % (rnd, tag, idle()), flush=True)
    p = subprocess.run([B, "-m", MD + "/" + MODELS["q4c"][0], "-ngl", "99", "-fa", "1", "-ub", "2048", "-b", "2048", *args, "-o", "jsonl"], capture_output=True, text=True, env={**{k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}, "LD_LIBRARY_PATH": D, **e}, cwd=D)
    for j in (json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")):
        k = "prompt %d" % j["n_prompt"] if j["n_prompt"] else "writing after %d" % j["n_depth"]; R.setdefault(k, {}).setdefault(tag, []).append(j["avg_ts"]); print("BENCH round %d %-13s %-22s %.2f t/s (+- %.2f)" % (rnd, tag, k, j["avg_ts"], j["stddev_ts"]), flush=True)
    if p.returncode: print("BENCH %s rc %d %s" % (tag, p.returncode, p.stderr[-300:]), flush=True)
A4 = [("today", {}), ("lists", {"LLAMA_QSA_ALLFIT_BYPASS": "0"}), ("today again", {})] if os.environ.get("XSPEED") else [("today", {}), ("lists", {"LLAMA_QSA_ALLFIT_BYPASS": "0"}), ("today again", {}), ("limit 64", {"LLAMA_QSA_ALLFIT_MAX_TOKENS": "64"})]
for rnd in (1, 2, 3):
    for tag, e in A4[(rnd - 1) % len(A4):] + A4[:(rnd - 1) % len(A4)]: bench(tag, e, rnd, ["-p", "1536,2048,8192,32768" if os.environ.get("XSPEED") else "1024,8192,32768", "-n", "0", "-r", "2" if os.environ.get("XSPEED") else "1"]); bench(tag, e, rnd, ["-p", "0", "-n", "160", "-d", "0,1500,8000", "-r", "2"])
med = lambda v: sorted(v)[len(v) // 2]
for k, v in R.items(): print("SPEED %-22s " % k + " | ".join("%s %.2f (%.3fx)" % (t, med(x), med(x) / med(v["today"])) for t, x in v.items()), flush=True)
print("SPEED OVER", flush=True)
