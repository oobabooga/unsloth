# usage: hold.py ARM C NGL   (env W, LOGS, MODEL, CORPUS, FILL_FRAC, FILL_TIMEOUT)
# With --lazy-mode off and the ballast held, start llama-server at the arm's planned -c, then
# speed (4096-token prompt + 128 decode, 3 reps) and a fill of FILL_FRAC of a slot's context.
# A 1 s sampler records peak server RSS, peak GTT used, min MemAvailable and min SwapFree.
import json, os, subprocess, sys, threading, time, urllib.request

arm, C, NGL = sys.argv[1], sys.argv[2], sys.argv[3]
W, LOGS, MODEL, CORPUS = (os.environ[k] for k in ("W", "LOGS", "MODEL", "CORPUS"))
FILL_FRAC = float(os.environ.get("FILL_FRAC", "0.90"))
FILL_TIMEOUT = int(os.environ.get("FILL_TIMEOUT", "5400"))
PORT = 18489
URL = f"http://127.0.0.1:{PORT}"
rows = open(f"{LOGS}/rows.csv", "a")
def row(test, metric, value, unit):
    rows.write(f"{test},{arm},{metric},{value},{unit}\n"); rows.flush()
    print(f"[{arm}] {test} {metric}={value} {unit}", flush=True)

def gtt_dev():
    for d in sorted(os.listdir("/sys/class/drm")):
        p = f"/sys/class/drm/{d}/device/mem_info_gtt_used"
        if d.startswith("card") and "-" not in d and os.path.exists(p):
            return f"/sys/class/drm/{d}/device"
GD = gtt_dev()
def meminfo(k):
    for l in open("/proc/meminfo"):
        if l.startswith(k + ":"):
            return int(l.split()[1]) * 1024

env = dict(os.environ)
if arm == "OFF":
    env["LLAMA_FIT_UMA_INPUT"] = "0"
else:
    env.pop("LLAMA_FIT_UMA_INPUT", None)
log = open(f"{LOGS}/server-{arm}.log", "w")
cmd = [f"{W}/src/build/bin/llama-server", "-m", MODEL, "-c", C, "-ngl", NGL, "-fa", "on", "--parallel", "4",
       "--lazy-mode", "off", "--fit", "off", "--port", str(PORT), "--no-webui"]
print(" ".join(cmd), flush=True)
t0 = time.time()
srv = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)

peak = {"rss": 0, "hwm": 0, "gtt": 0, "avail_min": 1 << 62, "swap_min": 1 << 62}
stop = threading.Event()
samples = open(f"{LOGS}/mem-{arm}.tsv", "w")
samples.write("t\trss_MiB\tgtt_used_MiB\tmem_avail_MiB\tswap_free_MiB\n")
def sampler():
    while not stop.is_set():
        try:
            st = open(f"/proc/{srv.pid}/status").read()
            rss = int(st.split("VmRSS:")[1].split()[0]) * 1024
            hwm = int(st.split("VmHWM:")[1].split()[0]) * 1024
        except Exception:
            rss = hwm = 0
        gtt = int(open(f"{GD}/mem_info_gtt_used").read())
        av, sw = meminfo("MemAvailable"), meminfo("SwapFree")
        peak["rss"] = max(peak["rss"], rss); peak["hwm"] = max(peak["hwm"], hwm); peak["gtt"] = max(peak["gtt"], gtt)
        peak["avail_min"] = min(peak["avail_min"], av); peak["swap_min"] = min(peak["swap_min"], sw)
        samples.write(f"{time.time()-t0:.0f}\t{rss>>20}\t{gtt>>20}\t{av>>20}\t{sw>>20}\n"); samples.flush()
        stop.wait(1)
threading.Thread(target=sampler, daemon=True).start()

def post(path, body, timeout):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

status = "running"
deadline = time.time() + 1200
while time.time() < deadline:
    if srv.poll() is not None:
        status = "died_at_load"; break
    try:
        if json.load(urllib.request.urlopen(URL + "/health", timeout=5)).get("status") == "ok":
            status = "up"; break
    except Exception:
        pass
    time.sleep(3)
if status == "running":
    status = "load_timeout"
row("hold", "load_seconds", f"{time.time()-t0:.0f}", "s")

_ids = []
def tokens(n):
    if _ids:
        ids = _ids
    else:
        text = open(CORPUS, encoding="utf-8").read()
        ids = post("/tokenize", {"content": text}, 600)["tokens"]; _ids.extend(ids)
    out = []
    while len(out) < n:
        out += ids
    return out[:n]

if status == "up":
    props = json.load(urllib.request.urlopen(URL + "/props", timeout=30))
    n_slot = props.get("default_generation_settings", {}).get("n_ctx") or int(C) // 4
    row("hold", "slot_n_ctx", n_slot, "tokens")
    # speed: fresh prompt each rep (cache_prompt off), greedy, fixed length
    pp, tg = [], []
    for rep in range(3):
        try:
            r = post("/completion", {"prompt": tokens(4096 + rep), "n_predict": 128, "temperature": 0, "ignore_eos": True,
                                     "cache_prompt": False}, 900)
            t = r["timings"]; pp.append(t["prompt_per_second"]); tg.append(t["predicted_per_second"])
            print(f"[{arm}] speed rep {rep}: pp {t['prompt_n']} tok {t['prompt_per_second']:.1f} t/s, "
                  f"tg {t['predicted_n']} tok {t['predicted_per_second']:.2f} t/s", flush=True)
        except Exception as e:
            print(f"[{arm}] speed rep {rep} failed: {e!r}", flush=True)
            if srv.poll() is not None:
                status = "died_in_speed"; break
    for i, v in enumerate(pp):
        row("speed:pp4096", f"rep{i}", f"{v:.2f}", "tok/s")
    for i, v in enumerate(tg):
        row("speed:tg128", f"rep{i}", f"{v:.2f}", "tok/s")
    if pp:
        row("speed:pp4096", "median", f"{sorted(pp)[len(pp)//2]:.2f}", "tok/s")
        row("speed:tg128", "median", f"{sorted(tg)[len(tg)//2]:.2f}", "tok/s")

if status == "up":
    n_fill = int(n_slot * FILL_FRAC) - 8
    row("hold", "fill_target", n_fill, "tokens")
    tf = time.time()
    try:
        r = post("/completion", {"prompt": tokens(n_fill), "n_predict": 8, "temperature": 0, "ignore_eos": True,
                                 "cache_prompt": False}, FILL_TIMEOUT)
        row("hold", "fill_prompt_tokens", r["timings"]["prompt_n"], "tokens")
        row("hold", "fill_pp", f"{r['timings']['prompt_per_second']:.2f}", "tok/s")
        status = "held"
    except Exception as e:
        status = "died_in_fill" if srv.poll() is not None else f"fill_error:{type(e).__name__}"
    row("hold", "fill_seconds", f"{time.time()-tf:.0f}", "s")
    # last progress line the server logged, in case the fill timed out
    prog = [l for l in open(f"{LOGS}/server-{arm}.log", errors="replace") if "progress" in l]
    if prog:
        print(f"[{arm}] last progress: {prog[-1].strip()}", flush=True)

alive = srv.poll() is None
if alive:
    srv.terminate()
    try:
        srv.wait(60)
    except subprocess.TimeoutExpired:
        srv.kill(); srv.wait()
rc = srv.returncode
stop.set(); time.sleep(1.5)
row("hold", "status", status, "")
row("hold", "server_exit", "alive_until_stopped" if alive else rc, "code")
row("hold", "peak_rss", peak["hwm"] >> 20 or peak["rss"] >> 20, "MiB")
row("hold", "peak_gtt_used", peak["gtt"] >> 20, "MiB")
row("hold", "min_mem_available", peak["avail_min"] >> 20, "MiB")
row("hold", "min_swap_free", peak["swap_min"] >> 20, "MiB")
oom = subprocess.run("dmesg 2>/dev/null | grep -iE 'out of memory|oom-kill|killed process' | tail -5; "
                     "journalctl -k --no-pager --since '-6h' 2>/dev/null | grep -iE 'out of memory|oom-kill|killed process' | tail -5",
                     shell=True, capture_output=True, text=True).stdout.strip()
srvoom = subprocess.run(["grep", "-iE", "out of memory|hipErrorOutOfMemory|failed to allocate|bad_alloc", f"{LOGS}/server-{arm}.log"],
                        capture_output=True, text=True).stdout.strip()
open(f"{LOGS}/oom-{arm}.txt", "w").write(f"kernel:\n{oom or '(none visible; dmesg may be restricted)'}\nserver log:\n{srvoom or '(none)'}\n")
row("hold", "kernel_oom_lines", len(oom.splitlines()) if oom else 0, "lines")
row("hold", "server_oom_lines", len(srvoom.splitlines()) if srvoom else 0, "lines")
