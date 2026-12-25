#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""vkstart.py WORK [--max-min 30] : where the time goes when a large model starts with Vulkan on this PC (integrated GPU).
Starts the public server b13656-mix-4a00bd3 (Vulkan, ROCm as control) and the public upstream build b13707 (Vulkan) with several load settings; per start: the phases from the server log, memory of the PC, the process and the GPU once per second, disk and paging.
Between the first starts vkbench.py measures the same memory types without llama.cpp. The most telling starts come first; what does not fit into --max-min is skipped. Last line: ALL DONE."""
import argparse, glob, hashlib, json, os, re, subprocess, sys, time, traceback, urllib.request, zipfile
import getfiles as G, winmem as M
A = argparse.ArgumentParser(); A.add_argument("work"); A.add_argument("--max-min", type=float, default=30); A.add_argument("--scale", type=float, default=1); A.add_argument("--versions", action="store_true", help="only 4a00bd3 against b13146: the start time of both, two starts each, and one start with 48 GiB of free RAM"); a = A.parse_args(); W = os.path.abspath(a.work); O = W + "/out_start"; [os.makedirs(x, exist_ok=True) for x in (O, W + "/m", W + "/bins")]; H = os.path.dirname(os.path.abspath(__file__)); NT = os.name == "nt"; EXE = "llama-server.exe" if NT else "llama-server"; PORT = 18475; LOG = open(O + "/REPORT.txt", "a", encoding="utf-8")
PL = json.load(open(H + "/plans.json")); TAG = "b13656-mix-4a00bd3"; REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-" % (TAG, TAG); UP = "https://github.com/ggml-org/llama.cpp/releases/download/b13707/llama-b13707-bin-win-vulkan-x64.zip"


def say(*x): s = time.strftime("%H:%M:%S ") + " ".join(map(str, x)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def path(n):
    b = os.path.join(W, "m", n); return b


def argv(m): return [path(x[1:]) if x[0] == "@" else x for x in PL[m]["argv"]]


def http(p, b=None, t=600): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, p), json.dumps(b).encode() if b else None, {"Content-Type": "application/json"}), timeout=t))


def files():
    """the three programs: folder per name, or None with the reason printed"""
    o = {}
    for k, u, h in (("vk", REL + "vulkan.zip", "ecbe0b3ad4b0532ced45e232c10f770a27bde6226dd7adf8ea30cda432f50a0a"), ("rocm", REL + "rocm-gfx1151.zip", "47a9b4f61babb9c13ade83a2f2321d4ee74a611bbdff662c2732c32b35f96f70"), ("up", UP, None)):
        try:
            z = W + "/m/" + u.rsplit("/", 1)[1]; d = W + "/bins/start_" + k
            if NT and h: say(G.get(u, h, W + "/m"))
            elif NT and not os.path.exists(z):
                b = G.req(u).read(); open(z, "wb").write(b); say(os.path.basename(z), len(b), "bytes, sha256", hashlib.sha256(b).hexdigest())
            if not glob.glob(d + "/**/" + EXE, recursive=True): zipfile.ZipFile(z).extractall(d)
            d = os.path.dirname(glob.glob(d + "/**/" + EXE, recursive=True)[0]); r = subprocess.run([os.path.join(d, EXE), "--version"], capture_output=True, text=True, errors="replace", timeout=180, env=dict(os.environ, PATH=d + os.pathsep + os.environ["PATH"])); say(k, "starts, exit", r.returncode, (r.stdout + r.stderr).strip()[:160].replace("\n", " ")); o[k] = d
        except Exception as x: say(k, "NOT USABLE:", repr(x)[:300])  # noqa: BLE001
    return o


OLD = [("b10796-mix-659e406", "27e27e16a197903874c444676527a740bb2701e9197cc252452c085c96dd048c"), ("b10995-mix-3e83366", "d9a6ba00754e2f7e12186d9e3f717a7e06ff505fae204a9e0c1fcec81527c433"), ("b11408-mix-1e24fc5", "431e211fb52cde0d7d3d9c58d515d801a95672f2abb9fd591c01cbc4c462cf87"), ("b12128-mix-2f23ac9", "6e6c85269037743cbf622beca6bd8bca8e77baebab4e200bde4c9c308debc569"), ("b13121-mix-284758d", "04c29137304f6ae827429bdca66bc1758ada1704fb131344e90761687af9823d"), ("b13146-mix-b2e591c", "5eb82f5548c4dac4eaf7bbd372a7a3ed8b8652208103678e9a4fa548e5d4a27c")]
MOD = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000%d-of-00002.gguf"


def vkpkg(tag, sha):
    """folder of a public Vulkan package, or None"""
    try:
        n = "app-%s-windows-x64-vulkan.zip" % tag; d = W + "/bins/start_" + tag
        if NT: say(G.get("https://github.com/unslothai/llama.cpp/releases/download/%s/%s" % (tag, n), sha, W + "/m"))
        if not glob.glob(d + "/**/" + EXE, recursive=True): zipfile.ZipFile(W + "/m/" + n).extractall(d)
        return os.path.dirname(glob.glob(d + "/**/" + EXE, recursive=True)[0])
    except Exception as x: say(tag, "NOT USABLE:", repr(x)[:300])  # noqa: BLE001


def basic(d):
    """the same options for an old and a new build; the lookup table stays in RAM where a build could leave it in the file"""
    h = subprocess.run([os.path.join(d, EXE), "--help"], capture_output=True, text=True, errors="replace", timeout=180, env=dict(os.environ, PATH=d + os.pathsep + os.environ["PATH"])); h = h.stdout + h.stderr; o = ["-m", path("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), "-c", "32768", "-ngl", "99", "--parallel", "1", "--flash-attn", "on"]
    for f, v in (("--fit", "off"), ("--lazy-mode", "off"), ("--verbosity", "4")): o += [f, v] if f + " " in h or f + "," in h else []
    return o


def oldest(cap, perf):
    """the oldest public Vulkan package that loads the file; if it is fast, the new one with the same options"""
    for t, h in OLD:
        d = vkpkg(t, h)
        if not d: continue
        n = "old_" + t; start(n, d, basic(d), {}, cap, perf); r = json.load(open(O + "/%s.json" % n))
        if r["exit"] is not None and not r["ready"]: say(t, "does not load this file, next one"); continue
        if r["ready"]: start("vk_q4_basic", B["vk"], basic(B["vk"]), {}, cap, perf)
        return


def hold(gib):
    """a process that keeps all but gib of the free RAM; ends with kill()"""
    c = "import ctypes, os, sys, time\nk = ctypes.windll.kernel32 if os.name == 'nt' else None\nn = int(sys.argv[1]); b = os.urandom(64 << 20); L = []\nk and k.SetProcessWorkingSetSize(ctypes.c_void_p(-1), ctypes.c_size_t((n + 32) << 26), ctypes.c_size_t((n + 64) << 26))\nfor i in range(n): x = ctypes.create_string_buffer(64 << 20); ctypes.memmove(x, b, 64 << 20); L.append((x, k.VirtualLock(ctypes.byref(x), ctypes.c_size_t(64 << 20)) if k else 0))\nprint('held', n / 16, 'GiB, locked', sum(bool(y) for _, y in L), 'of', n, flush=True); time.sleep(1200)"
    m = M.pc(); n = int((m["ram_free"] - gib) * 16)
    if n < 16 or m["commit_free"] < n / 16 + 45: say("RAM is not held: free %.0f, commit free %.0f GiB" % (m["ram_free"], m["commit_free"])); return None
    p = subprocess.Popen([sys.executable, "-c", c, str(n if NT else 2)], stdout=subprocess.PIPE, text=True); say(p.stdout.readline().strip(), M.pc()); return p


def versions(perf):
    new, old = vkpkg(TAG, "ecbe0b3ad4b0532ced45e232c10f770a27bde6226dd7adf8ea30cda432f50a0a"), vkpkg(*OLD[-1])
    if NT:
        for i, h in ((1, "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"), (2, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")): say(G.get(MOD % i, h, W + "/m"))
    for n, d in (("new_1", new), ("old_1", old), ("old_2", old), ("new_2", new)): start(n, d, basic(d), {}, 420, perf)
    bench("types", 0, 20, perf); bench("host", 23, 90, perf); bench("staged", 23, 90, perf); p = hold(48)
    if p:
        try: start("new_48g_free", new, basic(new), {}, 200, perf)
        finally: p.kill(); p.wait()


def shcache(): return round(sum(os.path.getsize(f) for d in ("AMD/VkCache", "AMD/DxCache", "AMD/DxcCache") for f in glob.glob(os.environ.get("LOCALAPPDATA", "/none") + "/" + d + "/**", recursive=True) if os.path.isfile(f)) / 2**20, 1)


PH = (("read model info", r"loading model tensors"), ("allocate", r"model buffer size"), ("weights", r"constructing llama_context|common_init_: added"), ("context", r"warming up the model"), ("warm-up", r"creating MTP draft|loading draft model|speculative|initializing slots|n_slots|chat template"), ("rest", r"listening on"))


def phases(f):
    """[(phase, seconds)] from the time stamps of the server log; the allocation ends with the last 'model buffer size' line before the weights"""
    o, i, t0, last = [], 0, 0.0, 0.0
    for x in open(f, encoding="utf-8", errors="replace"):
        z = re.match(r"(\d+)\.(\d+)\.(\d+)\.(\d+) ", x)
        if not z or i >= len(PH): continue
        t = int(z[1]) * 60 + int(z[2]) + int(z[3]) / 1e3; last = t
        if i == 1 and re.search(PH[1][1], x): o[1:] = [(PH[1][0], round(t - t0, 1))]; t1 = t; continue
        if i == 1 and len(o) > 1: t0 = t1; i = 2
        if i != 1 and re.search(PH[i][1], x): o.append((PH[i][0], round(t - t0, 1))); t0 = t; i += 1
    return o, (PH[i][0] if i < len(PH) else "done"), round(last, 1)


def start(name, d, ar, env, cap, perf):
    """one start: until ready or cap; then two short requests"""
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(env); e["PATH"] = d + os.pathsep + e["PATH"]; f = O + "/srv_%s.log" % name; sc = shcache(); b4 = M.pc(); t = time.time(); r = {"name": name, "argv": ar[ar.index("-c"):] if "-c" in ar else ar, "env": env}
    with open(f, "w") as g:
        p = subprocess.Popen([os.path.join(d, EXE)] + ar + ["--host", "127.0.0.1", "--port", str(PORT)], stdout=g, stderr=subprocess.STDOUT, env=e, cwd=d); s = M.Sampler(p); ok = False
        try:
            while time.time() - t < cap and p.poll() is None:
                try:
                    if http("/health", t=3).get("status") == "ok": ok = True; break
                except Exception: pass  # noqa: BLE001
                time.sleep(0.5)
            r["ready"] = round(time.time() - t, 1) if ok else None; r["exit"] = p.poll(); q = []
            if ok:
                for n in range(2): u = time.time(); j = http("/completion", {"prompt": "The capital of France is", "n_predict": 16, "temperature": 0, "cache_prompt": False}, 200); q.append([round(time.time() - u, 1), round(j["timings"]["predicted_per_second"], 1), j["content"][:40]])
            r["requests"] = q
        finally: p.kill(); p.wait(); r["mem"] = s.stop()
    r["wall"] = t; r["phases"], r["in"], last = phases(f); json.dump(r, open(O + "/%s.json" % name, "w"))
    say("START", name, "ready after %s s" % r["ready"] if ok else "NOT READY after %.0f s (cap %d, exit %s), was in phase '%s' (log stopped at %s s)" % (time.time() - t, cap, r["exit"], r["in"], last), "| phases", ", ".join("%s %.1f" % x for x in r["phases"]), "| first requests", q if ok else "-", "| shader cache %.1f -> %.1f MiB | before: RAM free %.1f, commit free %.1f of %.1f GiB" % (sc, shcache(), b4["ram_free"], b4["commit_free"], b4["commit_limit"]))
    say("   memory [first, lowest, highest, last]:", json.dumps(M.line([dict(x, wall=x["wall"]) for x in r["mem"]], t, 9e9))); not ok and r["exit"] is not None and say("   end of the log:", open(f, errors="replace").read()[-600:]); perf_line(perf, t, time.time()); time.sleep(4)


def perf_line(perf, a, b): time.sleep(1.5); say("   counters [first, lowest, highest, last] GiB, pages/s, %:", json.dumps(M.line(perf.rows(), a - 1, b)))


def bench(kind, gib, cap, perf):
    t = time.time(); f = O + "/bench_%s.txt" % kind
    try: subprocess.run([sys.executable, "-X", "utf8", H + "/vkbench.py", kind, str(gib * a.scale), str(cap)], stdout=open(f, "w"), stderr=subprocess.STDOUT, env=dict(os.environ, BENCH_OUT=O + "/bench_%s.json" % kind), timeout=cap * 2 + 60)
    except Exception as x: say("bench", kind, repr(x)[:200])  # noqa: BLE001
    x = open(f).read().splitlines(); say("BENCH", kind, "\n      ".join(y for y in x if '"block' not in y or re.search(r'"block (0|4|8|12|16|20)"', y))[-3500:]); perf_line(perf, t, time.time())


def main():
    global B
    if a.versions:
        say("vkstart, two versions", M.pc()); t0 = time.time(); perf = M.Perf(O + "/perf.csv")
        try: versions(perf)
        except Exception: say("ERROR", traceback.format_exc()[-700:])  # noqa: BLE001
        perf.stop(); say("ALL DONE after %.0f min" % ((time.time() - t0) / 60)); return
    say("vkstart", M.pc(), "| what else needs this PC now would falsify the result"); B = files(); q4 = argv("q4"); i3 = [x.replace("UD-Q4_K_XL", "UD-IQ3_XXS") for x in q4]; g = argv("g26"); lazy = list(q4); lazy[lazy.index("--lazy-mode") + 1] = "auto"; eg, eq = PL["g26"]["env"], PL["q4"]["env"]; k = g.index("--model-draft"); g1 = [x for i, x in enumerate(g) if i not in (k, k + 1) and not (g[i].startswith("--spec-") or g[i - 1].startswith("--spec-"))]
    u = lambda f, c: ["-m", path(f), "-c", str(c), "-ngl", "99", "--parallel", "1", "--flash-attn", "on"]; Q, GG = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"; t0 = time.time(); perf = M.Perf(O + "/perf.csv")  # noqa: E731
    J = [(60, lambda: start("rocm_q4", B["rocm"], q4, eq, 150, perf)), (330, lambda: start("vk_q4", B["vk"], q4, eq, 420, perf)), (150, lambda: oldest(150, perf)), (5, lambda: bench("types", 0, 20, perf)), (60, lambda: bench("host", 23, 120, perf)), (60, lambda: bench("staged", 23, 120, perf)),
         (120, lambda: start("vk_q4_mmap", B["vk"], q4 + ["--load-mode", "mmap"], eq, 150, perf)), (120, lambda: start("vk_q4_lazy", B["vk"], lazy, eq, 150, perf)), (90, lambda: start("vk_iq3", B["vk"], i3, eq, 180, perf)), (120, lambda: start("up_q4", B["up"], u(Q, 32768), {}, 180, perf)),
         (45, lambda: start("vk_gemma", B["vk"], g1, eg, 120, perf)), (45, lambda: start("up_gemma", B["up"], u(GG, 32768), {}, 120, perf)), (120, lambda: start("vk_q4_dio", B["vk"], q4 + ["--load-mode", "dio"], eq, 150, perf)), (30, lambda: start("rocm_q4_again", B["rocm"], q4, eq, 120, perf)), (100, lambda: start("vk_q4_debug", B["vk"], [("5" if q4[i - 1] == "--verbosity" else x) for i, x in enumerate(q4)], eq, 100, perf))]
    for est, f in J:
        if (time.time() - t0 + est) / 60 > a.max_min: say("no time left for one start of about %d s" % est); continue
        try: f()
        except Exception: say("ERROR", traceback.format_exc()[-500:])  # noqa: BLE001
    perf.stop(); say("ALL DONE after %.0f min" % ((time.time() - t0) / 60))


if __name__ == "__main__": main()
