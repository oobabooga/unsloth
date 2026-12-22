"""bench_cpu.py KIT MODELS OUT: consumer CPU test. Packed F16 kernel (0088) and tiled Q4_K (0086) on / off in whole renders, all logical CPUs and one thread per core; on hybrid Core CPUs also P cores only.
Env: ROUNDS (3), LIMIT_MIN (28: no new round after it). One render of every arm per round, order reversed every second round."""
import hashlib, json, multiprocessing as mp, os, re, shutil, subprocess, sys, time
from pathlib import Path
K, MD, O = (Path(x).resolve() for x in sys.argv[1:4]); O.mkdir(parents=True, exist_ok=True); R = int(os.environ.get("ROUNDS", 3)); LIM = float(os.environ.get("LIMIT_MIN", 28)) * 60; T0 = time.time()
def rd(p):
    try: return Path(p).read_text().strip()
    except OSError: return ""
def cpus(s): return [x for a in s.split(",") if a for x in (range(int(a.split("-")[0]), int(a.split("-")[-1]) + 1))]
C = rd("/proc/cpuinfo"); g = lambda k: (re.search(k + r"\s*: (.*)", C) or [0, "?"])[1]; aff = sorted(os.sched_getaffinity(0))
sib = {}; [sib.setdefault(rd(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") or str(c), []).append(c) for c in aff]
P = [c for c in cpus(rd("/sys/devices/cpu_core/cpus")) if c in aff]; Ecpu = [c for c in cpus(rd("/sys/devices/cpu_atom/cpus")) if c in aff]
def burn(n, t=3.0):   # CPU seconds per second that n busy processes really get
    def f(q):
        e = time.time() + t; c0 = time.process_time(); x = 0
        while time.time() < e: x += 1
        q.put(time.process_time() - c0)
    c = mp.get_context("fork"); q = c.Queue(); p = [c.Process(target=f, args=(q,)) for _ in range(n)]; [z.start() for z in p]; v = sum(q.get() for _ in p); [z.join() for z in p]; return round(v / t, 2)
st = lambda: {a: int(b) for a, b in re.findall(r"(\w+) (\d+)", rd("/sys/fs/cgroup/cpu.stat"))}
top = {"cpu": g("model name"), "family": g("cpu family"), "model": g("model"), "logical": len(aff), "cores": len(sib), "p_logical": len(P), "e": len(Ecpu), "cpu_max": rd("/sys/fs/cgroup/cpu.max"), "got": burn(len(aff)), "load": os.getloadavg(), "flags": [f for f in ("avx2", "avx512f", "avx512_vnni", "avx512_bf16", "avx_vnni", "amx_tile") if re.search(rf"\b{f}\b", C)], "governor": rd("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"), "mem_gb": round(int(re.search(r"MemTotal:\s*(\d+)", rd("/proc/meminfo"))[1]) / 1e6, 1)}
print("Z TOP", json.dumps(top), flush=True); rec = {"top": top, "runs": []}
full = top["got"] >= 0.93 * len(aff); TH = {}
if full: TH["all"] = (len(aff), None)
else: print("Z NOTE only %.1f of %d logical CPUs are ours: no all-threads setting" % (top["got"], len(aff)), flush=True)
if len(sib) <= top["got"] + 0.3 and len(sib) < len(aff): TH["core"] = (len(sib), None)
elif not full: TH["core"] = (max(1, int(top["got"])), None)
if P and Ecpu and full: one = [v[0] for v in sib.values() if v[0] in P]; TH["p_both"] = (len(P), P); TH["p_one"] = (len(one), P)   # P cores with both threads; one thread per P core (free to move inside the P cores)
rec["threads"] = {k: v[0] for k, v in TH.items()}; print("Z THREADS", rec["threads"], flush=True)
W = Path("/tmp/ccpu_w"); W.mkdir(exist_ok=True); zen4 = top["family"] == "25" and "avx512f" in top["flags"]; vnni = "avx_vnni" in top["flags"] and "avx512f" not in top["flags"]
def lib(n, src=None, keep=None):   # a copy of the build with other CPU libraries
    d = W / n; shutil.rmtree(d, ignore_errors=True); shutil.copytree(K / "bin", d, symlinks=True)
    if keep:
        [f.unlink() for f in d.glob("libggml-cpu-*.so") if f.name != f"libggml-cpu-{keep}.so"]
        if src: shutil.copy(K / src / f"libggml-cpu-{keep}.so", d)
    return d
B = lib("base"); p0, p1, r0, r1 = {"GGML_CPU_F16_PACKED": "0"}, {"GGML_CPU_F16_PACKED": "1"}, {"GGML_CPU_TILED_OVER_REPACK": "0"}, {"GGML_CPU_TILED_OVER_REPACK": "1"}
ARMS = {"sd15": {"old": (B, p0), "packed": (B, p1)}, "klein": {"old_repack": (B, {**p0, **r0}), "packed_repack": (B, {**p1, **r0}), "packed_tiled": (B, {**p1, **r1})}}
if vnni: V = lib("vnni", "vnni", "alderlake"); ARMS["klein"]["packed_repack_vnni"] = (V, {**p1, **r0})
if zen4: Z = lib("z4", "zen4gate", "zen4"); e = {"GGML_TEST_ZEN4_AVX512": "1"}; ARMS["sd15"]["packed_avx512"] = (Z, {**p1, **e}); ARMS["klein"]["packed_tiled_avx512"] = (Z, {**p1, **r1, **e})
M = {"sd15": ["-m", f"{MD}/v1-5-pruned-emaonly-fp16.safetensors", "--type", "f16", "--cfg-scale", "1", "--steps", "4"],
     "klein": ["--diffusion-model", f"{MD}/flux-3-image-klein-Q4_K_M.gguf", "--llm", f"{MD}/Qwen3-VL-4B-Instruct-Q8_0.gguf", "--vae", f"{MD}/diffusion_pytorch_model.safetensors", "--cfg-scale", "1", "--steps", "3", "--flow-shift", "16", "--mmap"]}
def go(m, a, th, tag):
    d, e = ARMS[m][a]; n, pin = TH[th]; o = O / f"{m}_{a}.png"; o.unlink(missing_ok=True); s0, l0 = st(), os.getloadavg()[0]
    cmd = (["taskset", "-c", ",".join(map(str, pin))] if pin else []) + [str(d / "sd-cli"), *M[m], "--sampling-method", "euler", "-W", "512", "-H", "512", "-s", "42", "--rng", "cpu", "--threads", str(n), "-p", "a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo", "-o", str(o), "-v"]
    t = time.time(); r = subprocess.run(cmd, env=dict({k: v for k, v in os.environ.items() if "TOKEN" not in k}, LD_LIBRARY_PATH=str(d), **e), capture_output=True, text=True, errors="replace", cwd=d); w = time.time() - t; y = r.stdout + r.stderr
    def q(*ps):
        for p in ps:
            v = [float(x[1]) / (1000 if x[2] == "ms" else 1) for x in re.finditer(p, y)]
            if v: return round(sum(v), 2)
    s1 = st(); z = {"m": m, "arm": a, "th": th, "n": n, "tag": tag, "rc": r.returncode, "wall": round(w, 2), "sampling": q(r"\] sampling completed, taking ([0-9.]+) ?(m?s)"), "vae": q(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)"), "te": q(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)"), "throttled_s": round((s1.get("throttled_usec", 0) - s0.get("throttled_usec", 0)) / 1e6, 2), "load": l0, "lib": re.findall(r"ggml-cpu-\w+", y)[:1], "png": hashlib.sha256(o.read_bytes()).hexdigest()[:12] if o.exists() else y[-500:]}
    if tag != "warm": rec["runs"].append(z)
    (O / "out.json").write_text(json.dumps(rec, indent=1)); print("Z", json.dumps(z), flush=True)
    if os.environ.get("LEAN_TIMED"): open(os.environ["LEAN_TIMED"], "a").write(f"{w:.1f}\n")
    return r.returncode == 0
for m in M:
    if not go(m, list(ARMS[m])[0], "all" if "all" in TH else list(TH)[0], "warm"): print("Z FAILED first render"); sys.exit(1)
for i in range(R):
    if time.time() - T0 > LIM: print("Z STOP time limit after round", i, flush=True); break
    J = [(m, a, th) for m in M for th in TH for a in ARMS[m]]
    for m, a, th in (J if i % 2 == 0 else J[::-1]): go(m, a, th, f"r{i}")
import statistics as S
for m in M:
    for th in TH:
        for a in ARMS[m]:
            v = [x for x in rec["runs"] if (x["m"], x["arm"], x["th"]) == (m, a, th) and x["rc"] == 0]
            if v: print("Z SUM", m, th, TH[th][0], a, "n", len(v), "wall %.1f [%.1f-%.1f] sampling %.1f vae %.1f throttled %.1f" % (S.median(x["wall"] for x in v), min(x["wall"] for x in v), max(x["wall"] for x in v), S.median(x["sampling"] or 0 for x in v), S.median(x["vae"] or 0 for x in v), sum(x["throttled_s"] for x in v)), sorted({x["png"] for x in v}), v[0]["lib"], flush=True)
shutil.rmtree(W, ignore_errors=True); print("Z ALLDONE", round(time.time() - T0), "s", flush=True)
